# CPU Benchmark Results

- Target profile: `mac-cpu`
- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`
- Benchmark commit: `bc8f4698f9340d07b411c27738e66c6c7e712cc3`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/mac-cpu/cpu/einsum/20261213_172430/cpu_ops_report.md`.


- Suite: `cpu/cpu_ops`
- Target profile: `mac-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/mac-cpu/cpu/einsum/20261213_172430/run.yaml`
- Timestamp: `2026-12-13T17:24:30.515709+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one CPU ops run under `data/results/mac-cpu/cpu/einsum/20261213_172430`.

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
- Python platform: `macOS-26.7.3-arm64-arm-64bit-Mach-O`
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


- CSV: `data/results/mac-cpu/cpu/einsum/20261213_172430/cpu_ops_t1_20261213_172430.csv`

### CPU Benchmark Items

Small rows use time/memory-bounded batches, normalized per operation. Tenferro eager/trace share a CPU execution scope outside timing. Eager primal and backward rows reuse a borrowed session entered before sampling. A backward row times the forward pass plus `EagerTensor::backward` run through that session's engine, one operation per sample; its gradients are checked against scalar references before timing, and accumulated gradients are cleared after every sample, outside timing. Raw JSONL records contain batch durations and operation counts.

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| batched | `batched_eigh` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.008 ± 0.001 | 0.008 ± 0.000 | 0.009 ± 0.004 | 0.017 ± 0.007 | - | - |
| batched | `batched_eigh` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.028 ± 0.008 | 0.022 ± 0.008 | 0.024 ± 0.014 | 0.044 ± 0.004 | - | - |
| batched | `batched_eigh` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.028 ± 0.005 | 0.024 ± 0.000 | 0.026 ± 0.004 | 0.040 ± 0.016 | - | - |
| batched | `batched_eigh` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.190 ± 0.002 | 0.095 ± 0.006 | 0.096 ± 0.017 | 0.114 ± 0.009 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.002 ± 0.003 | 0.003 ± 0.001 | 0.009 ± 0.003 | 0.087 ± 0.083 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.012 ± 0.008 | 0.123 ± 0.051 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `4x4xbatch1024 (native batch layout)` | - | 0.016 ± 0.002 | 0.015 ± 0.016 | 0.052 ± 0.063 | 0.109 ± 0.030 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.009 ± 0.001 | 0.098 ± 0.007 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.004 ± 0.001 | 0.003 ± 0.000 | 0.014 ± 0.003 | 0.101 ± 0.010 | - | - |
| batched | `batched_qr` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.006 ± 0.001 | 0.007 ± 0.003 | 0.008 ± 0.007 | 0.014 ± 0.007 | - | - |
| batched | `batched_qr` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.015 ± 0.001 | 0.013 ± 0.000 | 0.020 ± 0.003 | 0.033 ± 0.013 | - | - |
| batched | `batched_qr` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.010 ± 0.001 | 0.009 ± 0.000 | 0.012 ± 0.001 | 0.021 ± 0.008 | - | - |
| batched | `batched_qr` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.052 ± 0.016 | 0.029 ± 0.004 | 0.042 ± 0.006 | 0.052 ± 0.006 | - | - |
| batched | `batched_solve` | f64 | 1 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.006 ± 0.001 | 0.006 ± 0.004 | 0.011 ± 0.000 | 0.015 ± 0.010 | - | - |
| batched | `batched_solve` | f64 | 1 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.011 ± 0.000 | 0.009 ± 0.000 | 0.025 ± 0.009 | 0.018 ± 0.002 | - | - |
| batched | `batched_solve` | f64 | 1 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.006 ± 0.000 | 0.006 ± 0.000 | 0.013 ± 0.001 | 0.013 ± 0.002 | - | - |
| batched | `batched_solve` | f64 | 1 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.019 ± 0.004 | 0.012 ± 0.002 | 0.040 ± 0.020 | 0.029 ± 0.013 | - | - |
| batched | `batched_svd` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.013 ± 0.009 | 0.013 ± 0.002 | 0.018 ± 0.007 | 0.047 ± 0.009 | - | - |
| batched | `batched_svd` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.043 ± 0.005 | 0.038 ± 0.013 | 0.049 ± 0.035 | 0.222 ± 0.084 | - | - |
| batched | `batched_svd` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.042 ± 0.003 | 0.038 ± 0.001 | 0.048 ± 0.005 | 0.077 ± 0.003 | - | - |
| batched | `batched_svd` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.189 ± 0.099 | 0.144 ± 0.001 | 0.219 ± 0.056 | 0.278 ± 0.011 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.024 ± 0.001 | 0.007 ± 0.000 | 0.060 ± 0.004 | 0.010 ± 0.004 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.025 ± 0.002 | 0.007 ± 0.000 | 0.093 ± 0.022 | 0.010 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.025 ± 0.003 | 0.007 ± 0.000 | 0.066 ± 0.021 | 0.014 ± 0.005 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.087 ± 0.001 | 0.009 ± 0.001 | 0.087 ± 0.022 | 0.031 ± 0.003 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.050 ± 0.007 | 0.035 ± 0.009 | 0.048 ± 0.002 | 0.015 ± 0.002 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.045 ± 0.001 | 0.042 ± 0.001 | 0.065 ± 0.006 | 0.025 ± 0.003 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.042 ± 0.001 | 0.031 ± 0.003 | 0.051 ± 0.003 | 0.014 ± 0.002 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.142 ± 0.002 | 0.061 ± 0.006 | 0.091 ± 0.024 | 0.028 ± 0.019 | - | - |
| large | `eigh` | f64 | 1 | `64x64` | - | 0.434 ± 0.196 | 0.449 ± 0.144 | 0.340 ± 0.006 | 0.450 ± 0.184 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `256x256` | - | 18.027 ± 1.007 | 16.655 ± 4.819 | 5.983 ± 3.221 | 7.160 ± 0.303 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `512x512` | - | 111.116 ± 11.069 | 80.703 ± 11.586 | 33.510 ± 1.709 | 45.139 ± 1.204 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `256x256` | - | 9.003 ± 0.327 | 13.355 ± 2.299 | 5.003 ± 0.489 | 7.205 ± 1.547 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `512x512` | - | 67.338 ± 5.860 | 77.472 ± 5.040 | 31.477 ± 4.175 | 46.441 ± 10.630 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 1 | `256x256` | - | 9.822 ± 2.423 | 5.804 ± 6.520 | 2.547 ± 1.575 | 3.282 ± 2.480 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 1 | `512x512` | - | 101.401 ± 10.137 | 43.775 ± 7.637 | 17.900 ± 4.810 | 26.256 ± 4.031 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 1 | `256x256` | - | 9.602 ± 0.381 | 5.401 ± 0.104 | 1.623 ± 0.171 | 3.939 ± 1.346 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 1 | `512x512` | - | 83.873 ± 6.991 | 39.904 ± 4.774 | 10.075 ± 3.742 | 22.814 ± 5.343 | - | - |
| large | `grad_sum_matmul` | f64 | 1 | `64x64` | - | 0.028 ± 0.002 | 0.019 ± 0.002 | 0.011 ± 0.004 | 0.034 ± 0.002 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 1 | `64x64` | - | 0.074 ± 0.010 | 0.056 ± 0.024 | 0.056 ± 0.025 | 0.078 ± 0.028 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 1 | `256x256` | - | 15.344 ± 9.749 | 16.462 ± 1.926 | 2.976 ± 1.629 | 4.935 ± 0.287 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 1 | `512x512` | - | 120.377 ± 19.688 | 79.064 ± 8.906 | 18.814 ± 5.232 | 37.411 ± 3.834 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 1 | `256x256` | - | 11.719 ± 1.975 | 11.870 ± 5.270 | 2.757 ± 0.096 | 4.815 ± 0.256 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 1 | `512x512` | - | 107.090 ± 10.202 | 91.438 ± 22.921 | 17.369 ± 9.896 | 38.688 ± 8.182 | - | - |
| large | `grad_sum_solve_backward` | f64 | 1 | `64x64,rhs=1` | - | 0.083 ± 0.050 | 0.085 ± 0.055 | 0.071 ± 0.002 | 0.051 ± 0.011 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 1 | `256x256,rhs=1` | - | 2.025 ± 0.344 | 1.103 ± 0.775 | 0.700 ± 0.368 | 0.388 ± 0.131 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 1 | `512x512,rhs=1` | - | 8.026 ± 3.102 | 7.073 ± 0.483 | 3.144 ± 0.872 | 2.055 ± 0.253 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 1 | `256x256,rhs=1` | - | 0.626 ± 0.026 | 1.079 ± 0.113 | 0.793 ± 0.760 | 0.428 ± 0.062 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 1 | `512x512,rhs=1` | - | 3.797 ± 0.832 | 7.334 ± 3.168 | 4.400 ± 2.737 | 1.840 ± 0.152 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 1 | `64x64` | - | 0.588 ± 0.022 | 0.714 ± 0.434 | 0.529 ± 0.041 | 0.619 ± 0.401 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `256x256` | - | 25.431 ± 5.723 | 23.161 ± 4.407 | 12.742 ± 3.941 | 11.677 ± 0.304 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `512x512` | - | 170.925 ± 12.325 | 160.317 ± 6.806 | 79.924 ± 8.856 | 84.533 ± 5.597 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `256x256` | - | 16.432 ± 3.447 | 30.480 ± 6.276 | 10.214 ± 0.856 | 11.579 ± 0.483 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `512x512` | - | 107.361 ± 16.712 | 181.163 ± 18.481 | 66.557 ± 11.366 | 72.874 ± 1.371 | - | - |
| large | `matmul` | f64 | 1 | `128x128` | - | 0.109 ± 0.007 | 0.169 ± 0.017 | 0.030 ± 0.007 | 0.146 ± 0.106 | - | - |
| large | `matmul` | f64 | 1 | `256x256` | - | 0.935 ± 0.081 | 1.178 ± 0.504 | 0.185 ± 0.028 | 1.438 ± 0.172 | - | - |
| large | `matmul_rect` | f64 | 1 | `256x1024 * 1024x256` | - | 3.203 ± 0.063 | 4.817 ± 1.982 | 0.800 ± 0.200 | 4.246 ± 2.175 | - | - |
| large | `qr` | f64 | 1 | `64x64` | - | 0.118 ± 0.018 | 0.108 ± 0.044 | 0.075 ± 0.007 | 0.094 ± 0.030 | - | - |
| large | `solve` | f64 | 1 | `64x64,rhs=1` | - | 0.029 ± 0.005 | 0.048 ± 0.024 | 0.036 ± 0.035 | 0.045 ± 0.017 | - | - |
| large | `solve` | f64 | 1 | `64x64,rhs=16` | - | 0.028 ± 0.003 | 0.062 ± 0.021 | 0.050 ± 0.002 | 0.077 ± 0.048 | - | - |
| large | `solve` | f64 | 1 | `64x64,rhs=64` | - | 0.057 ± 0.014 | 0.098 ± 0.222 | 0.143 ± 0.120 | 0.166 ± 0.122 | - | - |
| large | `svd` | f64 | 1 | `64x64` | - | 0.561 ± 0.361 | 0.528 ± 0.079 | 0.439 ± 0.044 | 0.496 ± 0.024 | - | - |
| small | `eigh` | f64 | 1 | `2x2` | - | 0.004 ± 0.002 | 0.002 ± 0.000 | 0.004 ± 0.002 | 0.009 ± 0.002 | - | - |
| small | `eigh` | f64 | 1 | `4x4` | - | 0.004 ± 0.000 | 0.003 ± 0.000 | 0.007 ± 0.002 | 0.011 ± 0.005 | - | - |
| small | `eigh` | f64 | 1 | `8x8` | - | 0.008 ± 0.001 | 0.007 ± 0.005 | 0.011 ± 0.007 | 0.015 ± 0.003 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 1 | `2x2` | - | 0.002 ± 0.000 | 0.006 ± 0.007 | 0.009 ± 0.002 | 0.123 ± 0.118 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 1 | `4x4` | - | 0.002 ± 0.000 | 0.004 ± 0.000 | 0.009 ± 0.002 | 0.084 ± 0.017 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 1 | `8x8` | - | 0.003 ± 0.002 | 0.004 ± 0.000 | 0.017 ± 0.017 | 0.098 ± 0.019 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `2x2` | - | 0.072 ± 0.006 | 0.016 ± 0.001 | 0.077 ± 0.014 | 0.009 ± 0.016 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `4x4` | - | 0.085 ± 0.005 | 0.018 ± 0.001 | 0.082 ± 0.012 | 0.010 ± 0.001 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `8x8` | - | 0.081 ± 0.015 | 0.037 ± 0.011 | 0.089 ± 0.029 | 0.013 ± 0.003 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `2x2` | - | 0.030 ± 0.004 | 0.016 ± 0.005 | 0.087 ± 0.068 | 0.010 ± 0.010 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `4x4` | - | 0.035 ± 0.002 | 0.017 ± 0.001 | 0.103 ± 0.050 | 0.011 ± 0.001 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `8x8` | - | 0.034 ± 0.000 | 0.036 ± 0.015 | 0.088 ± 0.083 | 0.016 ± 0.006 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 1 | `2x2` | - | 0.214 ± 0.010 | 0.019 ± 0.002 | 0.208 ± 0.116 | 0.008 ± 0.006 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 1 | `4x4` | - | 0.159 ± 0.005 | 0.018 ± 0.002 | 0.120 ± 0.076 | 0.010 ± 0.002 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 1 | `8x8` | - | 0.159 ± 0.015 | 0.024 ± 0.008 | 0.208 ± 0.242 | 0.009 ± 0.004 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 1 | `2x2` | - | 0.081 ± 0.099 | 0.017 ± 0.000 | 0.106 ± 0.034 | 0.009 ± 0.002 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 1 | `4x4` | - | 0.077 ± 0.019 | 0.016 ± 0.000 | 0.085 ± 0.012 | 0.010 ± 0.001 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 1 | `8x8` | - | 0.078 ± 0.016 | 0.022 ± 0.005 | 0.159 ± 0.076 | 0.026 ± 0.008 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 1 | `2x2` | - | 0.031 ± 0.008 | 0.006 ± 0.000 | 0.038 ± 0.014 | 0.008 ± 0.001 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 1 | `4x4` | - | 0.024 ± 0.000 | 0.007 ± 0.005 | 0.028 ± 0.005 | 0.010 ± 0.005 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 1 | `8x8` | - | 0.025 ± 0.009 | 0.007 ± 0.006 | 0.034 ± 0.016 | 0.010 ± 0.001 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 1 | `2x2` | - | 0.181 ± 0.011 | 0.025 ± 0.003 | 0.111 ± 0.015 | 0.009 ± 0.001 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 1 | `4x4` | - | 0.180 ± 0.007 | 0.030 ± 0.021 | 0.091 ± 0.041 | 0.011 ± 0.005 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 1 | `8x8` | - | 0.292 ± 0.086 | 0.030 ± 0.005 | 0.205 ± 0.144 | 0.013 ± 0.008 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 1 | `2x2` | - | 0.073 ± 0.014 | 0.026 ± 0.003 | 0.129 ± 0.060 | 0.012 ± 0.007 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 1 | `4x4` | - | 0.063 ± 0.001 | 0.025 ± 0.001 | 0.088 ± 0.020 | 0.010 ± 0.001 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 1 | `8x8` | - | 0.066 ± 0.006 | 0.043 ± 0.017 | 0.377 ± 0.177 | 0.011 ± 0.010 | - | - |
| small | `grad_sum_solve_backward` | f64 | 1 | `2x2,rhs=1` | - | 0.036 ± 0.001 | 0.020 ± 0.001 | 0.049 ± 0.025 | 0.011 ± 0.003 | - | - |
| small | `grad_sum_solve_backward` | f64 | 1 | `4x4,rhs=1` | - | 0.036 ± 0.002 | 0.022 ± 0.010 | 0.041 ± 0.007 | 0.011 ± 0.004 | - | - |
| small | `grad_sum_solve_backward` | f64 | 1 | `8x8,rhs=1` | - | 0.036 ± 0.008 | 0.044 ± 0.011 | 0.050 ± 0.015 | 0.019 ± 0.014 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 1 | `2x2,rhs=1` | - | 0.076 ± 0.021 | 0.014 ± 0.001 | 0.317 ± 0.172 | 0.008 ± 0.001 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 1 | `4x4,rhs=1` | - | 0.061 ± 0.015 | 0.015 ± 0.000 | 0.169 ± 0.014 | 0.009 ± 0.004 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 1 | `8x8,rhs=1` | - | 0.056 ± 0.005 | 0.014 ± 0.002 | 0.273 ± 0.220 | 0.009 ± 0.013 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 1 | `2x2,rhs=1` | - | 0.037 ± 0.004 | 0.014 ± 0.001 | 0.134 ± 0.045 | 0.009 ± 0.001 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 1 | `4x4,rhs=1` | - | 0.047 ± 0.007 | 0.015 ± 0.000 | 0.080 ± 0.005 | 0.008 ± 0.001 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 1 | `8x8,rhs=1` | - | 0.033 ± 0.003 | 0.022 ± 0.007 | 0.109 ± 0.059 | 0.008 ± 0.002 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 1 | `2x2` | - | 0.029 ± 0.001 | 0.011 ± 0.001 | 0.063 ± 0.075 | 0.012 ± 0.001 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 1 | `4x4` | - | 0.037 ± 0.002 | 0.013 ± 0.000 | 0.040 ± 0.004 | 0.016 ± 0.002 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 1 | `8x8` | - | 0.038 ± 0.008 | 0.028 ± 0.012 | 0.056 ± 0.032 | 0.024 ± 0.006 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `2x2` | - | 0.057 ± 0.026 | 0.011 ± 0.000 | 0.116 ± 0.047 | 0.011 ± 0.002 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `4x4` | - | 0.060 ± 0.003 | 0.015 ± 0.002 | 0.112 ± 0.077 | 0.014 ± 0.002 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `8x8` | - | 0.087 ± 0.038 | 0.038 ± 0.004 | 0.206 ± 0.101 | 0.044 ± 0.025 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `2x2` | - | 0.031 ± 0.004 | 0.010 ± 0.000 | 0.089 ± 0.031 | 0.012 ± 0.002 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `4x4` | - | 0.030 ± 0.002 | 0.019 ± 0.010 | 0.073 ± 0.010 | 0.020 ± 0.010 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `8x8` | - | 0.036 ± 0.002 | 0.036 ± 0.012 | 0.102 ± 0.058 | 0.031 ± 0.006 | - | - |
| small | `matmul` | f64 | 1 | `2x2` | - | 0.002 ± 0.000 | 0.002 ± 0.002 | 0.001 ± 0.000 | 0.007 ± 0.006 | - | - |
| small | `matmul` | f64 | 1 | `32x32` | - | 0.005 ± 0.000 | 0.005 ± 0.009 | 0.002 ± 0.000 | 0.014 ± 0.005 | - | - |
| small | `matmul` | f64 | 1 | `4x4` | - | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.002 ± 0.001 | 0.005 ± 0.002 | - | - |
| small | `matmul` | f64 | 1 | `64x64` | - | 0.019 ± 0.002 | 0.031 ± 0.025 | 0.007 ± 0.000 | 0.029 ± 0.010 | - | - |
| small | `matmul` | f64 | 1 | `8x8` | - | 0.002 ± 0.002 | 0.002 ± 0.000 | 0.001 ± 0.001 | 0.007 ± 0.008 | - | - |
| small | `qr` | f64 | 1 | `2x2` | - | 0.005 ± 0.004 | 0.002 ± 0.000 | 0.003 ± 0.002 | 0.011 ± 0.008 | - | - |
| small | `qr` | f64 | 1 | `4x4` | - | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.004 ± 0.001 | 0.013 ± 0.006 | - | - |
| small | `qr` | f64 | 1 | `8x8` | - | 0.004 ± 0.000 | 0.003 ± 0.000 | 0.006 ± 0.004 | 0.010 ± 0.007 | - | - |
| small | `solve` | f64 | 1 | `2x2,rhs=1` | - | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.012 ± 0.006 | 0.007 ± 0.001 | - | - |
| small | `solve` | f64 | 1 | `2x2,rhs=4` | - | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.012 ± 0.010 | 0.007 ± 0.001 | - | - |
| small | `solve` | f64 | 1 | `4x4,rhs=1` | - | 0.004 ± 0.000 | 0.005 ± 0.003 | 0.010 ± 0.001 | 0.007 ± 0.001 | - | - |
| small | `solve` | f64 | 1 | `4x4,rhs=4` | - | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.010 ± 0.001 | 0.007 ± 0.013 | - | - |
| small | `solve` | f64 | 1 | `8x8,rhs=1` | - | 0.003 ± 0.000 | 0.005 ± 0.001 | 0.010 ± 0.002 | 0.007 ± 0.001 | - | - |
| small | `solve` | f64 | 1 | `8x8,rhs=4` | - | 0.004 ± 0.000 | 0.006 ± 0.002 | 0.010 ± 0.001 | 0.007 ± 0.000 | - | - |
| small | `svd` | f64 | 1 | `2x2` | - | 0.005 ± 0.001 | 0.004 ± 0.002 | 0.008 ± 0.002 | 0.022 ± 0.013 | - | - |
| small | `svd` | f64 | 1 | `4x4` | - | 0.005 ± 0.000 | 0.005 ± 0.003 | 0.009 ± 0.001 | 0.016 ± 0.001 | - | - |
| small | `svd` | f64 | 1 | `8x8` | - | 0.012 ± 0.003 | 0.009 ± 0.001 | 0.025 ± 0.015 | 0.025 ± 0.004 | - | - |

### Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch16 (native batch layout)`): `pytorch-cpu` is 10.1x faster than the slowest successful cell (`jax-cpu`, 0.087 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch16 (native batch layout)`): `tenferro-eager` is 40.3x faster than the slowest successful cell (`jax-cpu`, 0.087 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch16 (native batch layout)`): `tenferro-trace` is 34.2x faster than the slowest successful cell (`jax-cpu`, 0.087 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch64 (native batch layout)`): `pytorch-cpu` is 10.5x faster than the slowest successful cell (`jax-cpu`, 0.123 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch64 (native batch layout)`): `tenferro-eager` is 46.4x faster than the slowest successful cell (`jax-cpu`, 0.123 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch64 (native batch layout)`): `tenferro-trace` is 55.6x faster than the slowest successful cell (`jax-cpu`, 0.123 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch16 (native batch layout)`): `pytorch-cpu` is 11.2x faster than the slowest successful cell (`jax-cpu`, 0.098 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch16 (native batch layout)`): `tenferro-eager` is 34.3x faster than the slowest successful cell (`jax-cpu`, 0.098 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch16 (native batch layout)`): `tenferro-trace` is 44.3x faster than the slowest successful cell (`jax-cpu`, 0.098 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch64 (native batch layout)`): `tenferro-eager` is 27.1x faster than the slowest successful cell (`jax-cpu`, 0.101 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch64 (native batch layout)`): `tenferro-trace` is 35.9x faster than the slowest successful cell (`jax-cpu`, 0.101 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=1, shape=`2x2xbatch64 (native batch layout)`): `tenferro-trace` is 14.2x faster than the slowest successful cell (`pytorch-cpu`, 0.093 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`2x2`): `pytorch-cpu` is 13.5x faster than the slowest successful cell (`jax-cpu`, 0.123 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`2x2`): `tenferro-eager` is 55.3x faster than the slowest successful cell (`jax-cpu`, 0.123 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`2x2`): `tenferro-trace` is 19.0x faster than the slowest successful cell (`jax-cpu`, 0.123 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`4x4`): `tenferro-eager` is 38.7x faster than the slowest successful cell (`jax-cpu`, 0.084 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`4x4`): `tenferro-trace` is 18.7x faster than the slowest successful cell (`jax-cpu`, 0.084 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`8x8`): `tenferro-eager` is 34.0x faster than the slowest successful cell (`jax-cpu`, 0.098 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`8x8`): `tenferro-trace` is 22.4x faster than the slowest successful cell (`jax-cpu`, 0.098 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 25.4x faster than the slowest successful cell (`tenferro-eager`, 0.214 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=1, shape=`2x2`): `tenferro-trace` is 11.2x faster than the slowest successful cell (`tenferro-eager`, 0.214 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=1, shape=`4x4`): `jax-cpu` is 16.6x faster than the slowest successful cell (`tenferro-eager`, 0.159 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=1, shape=`8x8`): `jax-cpu` is 22.9x faster than the slowest successful cell (`pytorch-cpu`, 0.208 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 12.0x faster than the slowest successful cell (`pytorch-cpu`, 0.106 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 20.8x faster than the slowest successful cell (`tenferro-eager`, 0.181 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=1, shape=`4x4`): `jax-cpu` is 16.6x faster than the slowest successful cell (`tenferro-eager`, 0.180 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=1, shape=`8x8`): `jax-cpu` is 22.4x faster than the slowest successful cell (`tenferro-eager`, 0.292 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 10.5x faster than the slowest successful cell (`pytorch-cpu`, 0.129 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=1, shape=`8x8`): `jax-cpu` is 35.7x faster than the slowest successful cell (`pytorch-cpu`, 0.377 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`2x2,rhs=1`): `jax-cpu` is 39.9x faster than the slowest successful cell (`pytorch-cpu`, 0.317 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`2x2,rhs=1`): `tenferro-trace` is 22.4x faster than the slowest successful cell (`pytorch-cpu`, 0.317 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`4x4,rhs=1`): `jax-cpu` is 18.6x faster than the slowest successful cell (`pytorch-cpu`, 0.169 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`4x4,rhs=1`): `tenferro-trace` is 11.6x faster than the slowest successful cell (`pytorch-cpu`, 0.169 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`8x8,rhs=1`): `jax-cpu` is 30.9x faster than the slowest successful cell (`pytorch-cpu`, 0.273 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`8x8,rhs=1`): `tenferro-trace` is 18.9x faster than the slowest successful cell (`pytorch-cpu`, 0.273 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_vjp` (f64, threads=1, shape=`2x2,rhs=1`): `jax-cpu` is 15.3x faster than the slowest successful cell (`pytorch-cpu`, 0.134 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_vjp` (f64, threads=1, shape=`8x8,rhs=1`): `jax-cpu` is 13.4x faster than the slowest successful cell (`pytorch-cpu`, 0.109 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_jvp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 10.7x faster than the slowest successful cell (`pytorch-cpu`, 0.116 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_jvp` (f64, threads=1, shape=`2x2`): `tenferro-trace` is 10.6x faster than the slowest successful cell (`pytorch-cpu`, 0.116 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

### Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

No cell exceeded the conservative physical bound by more than 10x.

## Threads: 4

Source report: `data/results/mac-cpu/cpu/einsum/20261213_180232/cpu_ops_report.md`.


- Suite: `cpu/cpu_ops`
- Target profile: `mac-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/mac-cpu/cpu/einsum/20261213_180232/run.yaml`
- Timestamp: `2026-12-13T18:02:32.676276+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one CPU ops run under `data/results/mac-cpu/cpu/einsum/20261213_180232`.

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
- Python platform: `macOS-26.7.3-arm64-arm-64bit-Mach-O`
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


- CSV: `data/results/mac-cpu/cpu/einsum/20261213_180232/cpu_ops_t4_20261213_180232.csv`

### CPU Benchmark Items

Small rows use time/memory-bounded batches, normalized per operation. Tenferro eager/trace share a CPU execution scope outside timing. Eager primal and backward rows reuse a borrowed session entered before sampling. A backward row times the forward pass plus `EagerTensor::backward` run through that session's engine, one operation per sample; its gradients are checked against scalar references before timing, and accumulated gradients are cleared after every sample, outside timing. Raw JSONL records contain batch durations and operation counts.

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| batched | `batched_eigh` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.008 ± 0.001 | 0.009 ± 0.003 | 0.009 ± 0.000 | 0.015 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.031 ± 0.014 | 0.022 ± 0.001 | 0.021 ± 0.000 | 0.068 ± 0.004 | - | - |
| batched | `batched_eigh` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.034 ± 0.015 | 0.030 ± 0.016 | 0.026 ± 0.020 | 0.031 ± 0.001 | - | - |
| batched | `batched_eigh` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.095 ± 0.014 | 0.092 ± 0.001 | 0.093 ± 0.012 | 0.221 ± 0.132 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.002 ± 0.000 | 0.003 ± 0.001 | 0.010 ± 0.004 | 0.077 ± 0.004 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.004 ± 0.002 | 0.002 ± 0.000 | 0.009 ± 0.004 | 0.086 ± 0.009 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `4x4xbatch1024 (native batch layout)` | - | 0.017 ± 0.001 | 0.014 ± 0.000 | 0.109 ± 0.026 | 0.314 ± 0.133 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.004 ± 0.002 | 0.002 ± 0.001 | 0.012 ± 0.010 | 0.092 ± 0.012 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.013 ± 0.004 | 0.075 ± 0.023 | - | - |
| batched | `batched_qr` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.006 ± 0.002 | 0.006 ± 0.005 | 0.039 ± 0.024 | 0.013 ± 0.004 | - | - |
| batched | `batched_qr` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.017 ± 0.008 | 0.013 ± 0.000 | 0.044 ± 0.037 | 0.026 ± 0.001 | - | - |
| batched | `batched_qr` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.012 ± 0.003 | 0.010 ± 0.003 | 0.072 ± 0.030 | 0.019 ± 0.013 | - | - |
| batched | `batched_qr` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.028 ± 0.009 | 0.026 ± 0.001 | 0.102 ± 0.028 | 0.130 ± 0.057 | - | - |
| batched | `batched_solve` | f64 | 4 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.005 ± 0.000 | 0.007 ± 0.004 | 0.058 ± 0.026 | 0.009 ± 0.001 | - | - |
| batched | `batched_solve` | f64 | 4 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.011 ± 0.003 | 0.009 ± 0.000 | 0.077 ± 0.021 | 0.035 ± 0.008 | - | - |
| batched | `batched_solve` | f64 | 4 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.010 ± 0.003 | 0.007 ± 0.002 | 0.096 ± 0.006 | 0.010 ± 0.001 | - | - |
| batched | `batched_solve` | f64 | 4 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.015 ± 0.005 | 0.012 ± 0.000 | 0.081 ± 0.032 | 0.048 ± 0.004 | - | - |
| batched | `batched_svd` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.012 ± 0.000 | 0.018 ± 0.006 | 0.025 ± 0.012 | 0.042 ± 0.002 | - | - |
| batched | `batched_svd` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.043 ± 0.010 | 0.035 ± 0.000 | 0.045 ± 0.002 | 0.140 ± 0.008 | - | - |
| batched | `batched_svd` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.038 ± 0.008 | 0.040 ± 0.005 | 0.078 ± 0.069 | 0.070 ± 0.006 | - | - |
| batched | `batched_svd` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.158 ± 0.121 | 0.138 ± 0.002 | 0.167 ± 0.009 | 0.278 ± 0.030 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.026 ± 0.005 | 0.008 ± 0.004 | 0.056 ± 0.005 | 0.008 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.026 ± 0.004 | 0.007 ± 0.000 | 0.069 ± 0.016 | 0.009 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.081 ± 0.000 | 0.007 ± 0.000 | 0.065 ± 0.001 | 0.032 ± 0.003 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.028 ± 0.001 | 0.009 ± 0.000 | 0.071 ± 0.004 | 0.070 ± 0.007 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.126 ± 0.067 | 0.044 ± 0.028 | 0.122 ± 0.060 | 0.013 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.046 ± 0.001 | 0.042 ± 0.000 | 0.144 ± 0.037 | 0.046 ± 0.002 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.043 ± 0.002 | 0.032 ± 0.002 | 0.229 ± 0.148 | 0.029 ± 0.015 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.052 ± 0.001 | 0.056 ± 0.002 | 0.129 ± 0.031 | 0.057 ± 0.009 | - | - |
| large | `eigh` | f64 | 4 | `64x64` | - | 0.299 ± 0.013 | 0.342 ± 0.029 | 0.326 ± 0.109 | 0.365 ± 0.071 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `256x256` | - | 19.377 ± 2.595 | 11.460 ± 0.129 | 6.165 ± 0.153 | 6.381 ± 0.264 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `512x512` | - | 96.711 ± 9.149 | 61.415 ± 0.576 | 32.423 ± 0.141 | 36.258 ± 0.598 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `256x256` | - | 8.666 ± 0.226 | 12.003 ± 2.525 | 5.508 ± 0.466 | 6.434 ± 0.078 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `512x512` | - | 54.491 ± 10.016 | 61.747 ± 0.855 | 28.360 ± 3.239 | 36.096 ± 0.239 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 4 | `256x256` | - | 9.809 ± 0.970 | 6.237 ± 0.577 | 2.830 ± 1.238 | 2.519 ± 0.078 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 4 | `512x512` | - | 58.462 ± 1.177 | 30.809 ± 5.419 | 17.403 ± 3.219 | 12.955 ± 1.395 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 4 | `256x256` | - | 8.711 ± 0.439 | 6.350 ± 0.587 | 3.063 ± 1.605 | 4.649 ± 1.477 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 4 | `512x512` | - | 56.085 ± 1.451 | 44.298 ± 9.949 | 10.913 ± 2.715 | 14.247 ± 0.118 | - | - |
| large | `grad_sum_matmul` | f64 | 4 | `64x64` | - | 0.067 ± 0.022 | 0.037 ± 0.005 | 0.012 ± 0.011 | 0.049 ± 0.019 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 4 | `64x64` | - | 0.208 ± 0.074 | 0.083 ± 0.020 | 0.049 ± 0.004 | 0.132 ± 0.114 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 4 | `256x256` | - | 16.729 ± 2.123 | 7.868 ± 0.133 | 3.614 ± 0.258 | 4.175 ± 0.235 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 4 | `512x512` | - | 78.879 ± 2.889 | 48.489 ± 2.977 | 15.393 ± 2.103 | 23.271 ± 0.635 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 4 | `256x256` | - | 12.724 ± 7.945 | 9.518 ± 0.651 | 3.479 ± 0.126 | 4.240 ± 0.163 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 4 | `512x512` | - | 64.942 ± 1.190 | 48.648 ± 1.237 | 16.599 ± 0.350 | 23.366 ± 2.271 | - | - |
| large | `grad_sum_solve_backward` | f64 | 4 | `64x64,rhs=1` | - | 0.244 ± 0.029 | 0.129 ± 0.002 | 0.076 ± 0.007 | 0.068 ± 0.012 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 4 | `256x256,rhs=1` | - | 2.054 ± 0.061 | 1.823 ± 0.225 | 0.795 ± 0.746 | 0.418 ± 0.031 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 4 | `512x512,rhs=1` | - | 9.601 ± 0.452 | 10.755 ± 2.842 | 2.265 ± 0.118 | 1.951 ± 0.067 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 4 | `256x256,rhs=1` | - | 1.005 ± 0.055 | 2.093 ± 0.138 | 1.225 ± 0.634 | 0.402 ± 0.010 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 4 | `512x512,rhs=1` | - | 5.841 ± 0.229 | 15.017 ± 9.001 | 3.401 ± 0.249 | 1.786 ± 0.464 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 4 | `64x64` | - | 0.762 ± 1.169 | 1.042 ± 0.145 | 0.495 ± 0.032 | 0.527 ± 0.016 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `256x256` | - | 33.654 ± 5.482 | 22.773 ± 3.326 | 9.962 ± 0.728 | 12.044 ± 1.787 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `512x512` | - | 162.337 ± 9.096 | 154.982 ± 21.152 | 63.285 ± 0.583 | 62.679 ± 1.085 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `256x256` | - | 14.645 ± 4.764 | 20.379 ± 0.823 | 10.026 ± 1.164 | 10.924 ± 0.384 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `512x512` | - | 90.342 ± 5.751 | 119.918 ± 8.519 | 57.054 ± 2.147 | 62.593 ± 0.908 | - | - |
| large | `matmul` | f64 | 4 | `128x128` | - | 0.158 ± 0.006 | 0.169 ± 0.011 | 0.027 ± 0.003 | 0.195 ± 0.032 | - | - |
| large | `matmul` | f64 | 4 | `256x256` | - | 0.733 ± 0.071 | 0.711 ± 0.046 | 0.184 ± 0.013 | 0.672 ± 0.103 | - | - |
| large | `matmul_rect` | f64 | 4 | `256x1024 * 1024x256` | - | 2.371 ± 0.093 | 3.412 ± 0.466 | 0.689 ± 0.078 | 2.426 ± 0.247 | - | - |
| large | `qr` | f64 | 4 | `64x64` | - | 0.099 ± 0.025 | 0.090 ± 0.002 | 0.112 ± 0.014 | 0.092 ± 0.017 | - | - |
| large | `solve` | f64 | 4 | `64x64,rhs=1` | - | 0.024 ± 0.003 | 0.021 ± 0.001 | 0.038 ± 0.026 | 0.075 ± 0.017 | - | - |
| large | `solve` | f64 | 4 | `64x64,rhs=16` | - | 0.030 ± 0.004 | 0.026 ± 0.000 | 0.051 ± 0.011 | 0.058 ± 0.011 | - | - |
| large | `solve` | f64 | 4 | `64x64,rhs=64` | - | 0.075 ± 0.118 | 0.044 ± 0.000 | 0.080 ± 0.036 | 0.347 ± 0.156 | - | - |
| large | `svd` | f64 | 4 | `64x64` | - | 0.480 ± 0.036 | 0.561 ± 0.083 | 0.422 ± 0.070 | 0.510 ± 0.058 | - | - |
| small | `eigh` | f64 | 4 | `2x2` | - | 0.003 ± 0.000 | 0.003 ± 0.001 | 0.011 ± 0.010 | 0.008 ± 0.002 | - | - |
| small | `eigh` | f64 | 4 | `4x4` | - | 0.009 ± 0.001 | 0.005 ± 0.006 | 0.006 ± 0.001 | 0.012 ± 0.002 | - | - |
| small | `eigh` | f64 | 4 | `8x8` | - | 0.008 ± 0.000 | 0.007 ± 0.001 | 0.012 ± 0.010 | 0.013 ± 0.002 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 4 | `2x2` | - | 0.003 ± 0.000 | 0.005 ± 0.001 | 0.009 ± 0.001 | 0.097 ± 0.037 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 4 | `4x4` | - | 0.002 ± 0.000 | 0.005 ± 0.001 | 0.009 ± 0.002 | 0.081 ± 0.011 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 4 | `8x8` | - | 0.002 ± 0.000 | 0.005 ± 0.000 | 0.021 ± 0.006 | 0.086 ± 0.005 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `2x2` | - | 0.068 ± 0.000 | 0.019 ± 0.011 | 0.076 ± 0.007 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `4x4` | - | 0.071 ± 0.000 | 0.019 ± 0.004 | 0.072 ± 0.007 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `8x8` | - | 0.087 ± 0.039 | 0.026 ± 0.001 | 0.084 ± 0.013 | 0.027 ± 0.017 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `2x2` | - | 0.033 ± 0.005 | 0.028 ± 0.016 | 0.061 ± 0.008 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `4x4` | - | 0.035 ± 0.001 | 0.018 ± 0.000 | 0.084 ± 0.017 | 0.010 ± 0.001 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `8x8` | - | 0.040 ± 0.002 | 0.024 ± 0.000 | 0.074 ± 0.003 | 0.024 ± 0.015 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 4 | `2x2` | - | 0.177 ± 0.008 | 0.027 ± 0.018 | 0.475 ± 0.063 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 4 | `4x4` | - | 0.155 ± 0.007 | 0.019 ± 0.000 | 0.285 ± 0.097 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 4 | `8x8` | - | 0.159 ± 0.005 | 0.020 ± 0.001 | 0.370 ± 0.006 | 0.013 ± 0.013 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 4 | `2x2` | - | 0.082 ± 0.003 | 0.020 ± 0.016 | 0.254 ± 0.132 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 4 | `4x4` | - | 0.073 ± 0.005 | 0.017 ± 0.000 | 0.329 ± 0.108 | 0.008 ± 0.001 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 4 | `8x8` | - | 0.077 ± 0.007 | 0.019 ± 0.006 | 0.167 ± 0.094 | 0.017 ± 0.008 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 4 | `2x2` | - | 0.026 ± 0.008 | 0.008 ± 0.003 | 0.058 ± 0.031 | 0.008 ± 0.001 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 4 | `4x4` | - | 0.024 ± 0.001 | 0.006 ± 0.001 | 0.027 ± 0.004 | 0.009 ± 0.004 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 4 | `8x8` | - | 0.024 ± 0.001 | 0.007 ± 0.000 | 0.035 ± 0.035 | 0.009 ± 0.008 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 4 | `2x2` | - | 0.180 ± 0.002 | 0.042 ± 0.011 | 0.221 ± 0.078 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 4 | `4x4` | - | 0.182 ± 0.001 | 0.026 ± 0.000 | 0.203 ± 0.032 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 4 | `8x8` | - | 0.194 ± 0.010 | 0.028 ± 0.004 | 0.173 ± 0.017 | 0.025 ± 0.008 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 4 | `2x2` | - | 0.067 ± 0.006 | 0.033 ± 0.003 | 0.221 ± 0.083 | 0.008 ± 0.001 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 4 | `4x4` | - | 0.067 ± 0.001 | 0.026 ± 0.001 | 0.204 ± 0.123 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 4 | `8x8` | - | 0.072 ± 0.002 | 0.031 ± 0.005 | 0.163 ± 0.023 | 0.021 ± 0.018 | - | - |
| small | `grad_sum_solve_backward` | f64 | 4 | `2x2,rhs=1` | - | 0.039 ± 0.006 | 0.034 ± 0.019 | 0.060 ± 0.023 | 0.010 ± 0.001 | - | - |
| small | `grad_sum_solve_backward` | f64 | 4 | `4x4,rhs=1` | - | 0.038 ± 0.000 | 0.022 ± 0.001 | 0.058 ± 0.048 | 0.010 ± 0.001 | - | - |
| small | `grad_sum_solve_backward` | f64 | 4 | `8x8,rhs=1` | - | 0.037 ± 0.001 | 0.023 ± 0.000 | 0.048 ± 0.003 | 0.010 ± 0.002 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 4 | `2x2,rhs=1` | - | 0.064 ± 0.004 | 0.015 ± 0.007 | 0.163 ± 0.012 | 0.008 ± 0.001 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 4 | `4x4,rhs=1` | - | 0.057 ± 0.002 | 0.015 ± 0.001 | 0.175 ± 0.018 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 4 | `8x8,rhs=1` | - | 0.056 ± 0.009 | 0.015 ± 0.001 | 0.166 ± 0.023 | 0.010 ± 0.005 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 4 | `2x2,rhs=1` | - | 0.043 ± 0.001 | 0.016 ± 0.003 | 0.083 ± 0.025 | 0.008 ± 0.001 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 4 | `4x4,rhs=1` | - | 0.036 ± 0.001 | 0.015 ± 0.000 | 0.085 ± 0.028 | 0.009 ± 0.002 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 4 | `8x8,rhs=1` | - | 0.038 ± 0.002 | 0.016 ± 0.000 | 0.081 ± 0.006 | 0.010 ± 0.003 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 4 | `2x2` | - | 0.031 ± 0.009 | 0.011 ± 0.006 | 0.036 ± 0.014 | 0.011 ± 0.001 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 4 | `4x4` | - | 0.037 ± 0.006 | 0.015 ± 0.002 | 0.040 ± 0.002 | 0.014 ± 0.001 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 4 | `8x8` | - | 0.036 ± 0.001 | 0.023 ± 0.001 | 0.058 ± 0.038 | 0.046 ± 0.008 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `2x2` | - | 0.058 ± 0.001 | 0.016 ± 0.009 | 0.177 ± 0.147 | 0.010 ± 0.001 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `4x4` | - | 0.064 ± 0.010 | 0.014 ± 0.000 | 0.126 ± 0.017 | 0.015 ± 0.003 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `8x8` | - | 0.075 ± 0.007 | 0.024 ± 0.000 | 0.123 ± 0.010 | 0.027 ± 0.018 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `2x2` | - | 0.031 ± 0.001 | 0.018 ± 0.007 | 0.090 ± 0.053 | 0.010 ± 0.001 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `4x4` | - | 0.033 ± 0.002 | 0.014 ± 0.001 | 0.083 ± 0.011 | 0.013 ± 0.001 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `8x8` | - | 0.041 ± 0.005 | 0.023 ± 0.001 | 0.076 ± 0.005 | 0.051 ± 0.009 | - | - |
| small | `matmul` | f64 | 4 | `2x2` | - | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.001 ± 0.000 | 0.006 ± 0.002 | - | - |
| small | `matmul` | f64 | 4 | `32x32` | - | 0.006 ± 0.002 | 0.005 ± 0.003 | 0.002 ± 0.000 | 0.016 ± 0.002 | - | - |
| small | `matmul` | f64 | 4 | `4x4` | - | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.001 ± 0.000 | 0.006 ± 0.003 | - | - |
| small | `matmul` | f64 | 4 | `64x64` | - | 0.028 ± 0.005 | 0.036 ± 0.038 | 0.007 ± 0.000 | 0.062 ± 0.010 | - | - |
| small | `matmul` | f64 | 4 | `8x8` | - | 0.002 ± 0.000 | 0.002 ± 0.001 | 0.002 ± 0.000 | 0.011 ± 0.011 | - | - |
| small | `qr` | f64 | 4 | `2x2` | - | 0.003 ± 0.000 | 0.004 ± 0.002 | 0.036 ± 0.013 | 0.008 ± 0.003 | - | - |
| small | `qr` | f64 | 4 | `4x4` | - | 0.003 ± 0.000 | 0.003 ± 0.002 | 0.053 ± 0.006 | 0.008 ± 0.000 | - | - |
| small | `qr` | f64 | 4 | `8x8` | - | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.033 ± 0.014 | 0.009 ± 0.006 | - | - |
| small | `solve` | f64 | 4 | `2x2,rhs=1` | - | 0.004 ± 0.000 | 0.008 ± 0.002 | 0.010 ± 0.005 | 0.006 ± 0.004 | - | - |
| small | `solve` | f64 | 4 | `2x2,rhs=4` | - | 0.004 ± 0.000 | 0.005 ± 0.002 | 0.012 ± 0.005 | 0.006 ± 0.002 | - | - |
| small | `solve` | f64 | 4 | `4x4,rhs=1` | - | 0.004 ± 0.000 | 0.005 ± 0.003 | 0.011 ± 0.002 | 0.007 ± 0.002 | - | - |
| small | `solve` | f64 | 4 | `4x4,rhs=4` | - | 0.004 ± 0.000 | 0.005 ± 0.001 | 0.009 ± 0.000 | 0.006 ± 0.002 | - | - |
| small | `solve` | f64 | 4 | `8x8,rhs=1` | - | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.015 ± 0.008 | 0.006 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `8x8,rhs=4` | - | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.011 ± 0.001 | 0.006 ± 0.000 | - | - |
| small | `svd` | f64 | 4 | `2x2` | - | 0.005 ± 0.000 | 0.003 ± 0.000 | 0.009 ± 0.003 | 0.012 ± 0.002 | - | - |
| small | `svd` | f64 | 4 | `4x4` | - | 0.005 ± 0.000 | 0.008 ± 0.004 | 0.010 ± 0.001 | 0.014 ± 0.002 | - | - |
| small | `svd` | f64 | 4 | `8x8` | - | 0.010 ± 0.000 | 0.010 ± 0.001 | 0.021 ± 0.009 | 0.024 ± 0.014 | - | - |

### Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch16 (native batch layout)`): `tenferro-eager` is 36.3x faster than the slowest successful cell (`jax-cpu`, 0.077 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch16 (native batch layout)`): `tenferro-trace` is 29.4x faster than the slowest successful cell (`jax-cpu`, 0.077 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch64 (native batch layout)`): `tenferro-eager` is 22.6x faster than the slowest successful cell (`jax-cpu`, 0.086 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch64 (native batch layout)`): `tenferro-trace` is 39.8x faster than the slowest successful cell (`jax-cpu`, 0.086 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch1024 (native batch layout)`): `tenferro-eager` is 18.8x faster than the slowest successful cell (`jax-cpu`, 0.314 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch1024 (native batch layout)`): `tenferro-trace` is 22.6x faster than the slowest successful cell (`jax-cpu`, 0.314 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch16 (native batch layout)`): `tenferro-eager` is 22.3x faster than the slowest successful cell (`jax-cpu`, 0.092 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch16 (native batch layout)`): `tenferro-trace` is 38.7x faster than the slowest successful cell (`jax-cpu`, 0.092 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch64 (native batch layout)`): `tenferro-eager` is 22.4x faster than the slowest successful cell (`jax-cpu`, 0.075 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch64 (native batch layout)`): `tenferro-trace` is 25.9x faster than the slowest successful cell (`jax-cpu`, 0.075 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_solve` (f64, threads=4, shape=`2x2xbatch16 (native batch layout),rhs=1`): `tenferro-eager` is 11.4x faster than the slowest successful cell (`pytorch-cpu`, 0.058 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_solve` (f64, threads=4, shape=`4x4xbatch16 (native batch layout),rhs=1`): `tenferro-eager` is 10.0x faster than the slowest successful cell (`pytorch-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_solve` (f64, threads=4, shape=`4x4xbatch16 (native batch layout),rhs=1`): `tenferro-trace` is 14.5x faster than the slowest successful cell (`pytorch-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=4, shape=`4x4xbatch16 (native batch layout)`): `tenferro-trace` is 11.5x faster than the slowest successful cell (`tenferro-eager`, 0.081 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`2x2`): `pytorch-cpu` is 10.9x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`2x2`): `tenferro-eager` is 38.2x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`2x2`): `tenferro-trace` is 21.0x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`4x4`): `tenferro-eager` is 34.2x faster than the slowest successful cell (`jax-cpu`, 0.081 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`4x4`): `tenferro-trace` is 17.3x faster than the slowest successful cell (`jax-cpu`, 0.081 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`8x8`): `tenferro-eager` is 38.0x faster than the slowest successful cell (`jax-cpu`, 0.086 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`8x8`): `tenferro-trace` is 18.7x faster than the slowest successful cell (`jax-cpu`, 0.086 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_eigh_jvp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 10.1x faster than the slowest successful cell (`pytorch-cpu`, 0.076 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 60.7x faster than the slowest successful cell (`pytorch-cpu`, 0.475 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`2x2`): `tenferro-trace` is 17.6x faster than the slowest successful cell (`pytorch-cpu`, 0.475 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 34.1x faster than the slowest successful cell (`pytorch-cpu`, 0.285 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`4x4`): `tenferro-trace` is 15.4x faster than the slowest successful cell (`pytorch-cpu`, 0.285 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`8x8`): `jax-cpu` is 27.6x faster than the slowest successful cell (`pytorch-cpu`, 0.370 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`8x8`): `tenferro-trace` is 18.3x faster than the slowest successful cell (`pytorch-cpu`, 0.370 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 31.9x faster than the slowest successful cell (`pytorch-cpu`, 0.254 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=4, shape=`2x2`): `tenferro-trace` is 13.0x faster than the slowest successful cell (`pytorch-cpu`, 0.254 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 39.2x faster than the slowest successful cell (`pytorch-cpu`, 0.329 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=4, shape=`4x4`): `tenferro-trace` is 19.2x faster than the slowest successful cell (`pytorch-cpu`, 0.329 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 26.8x faster than the slowest successful cell (`pytorch-cpu`, 0.221 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 22.5x faster than the slowest successful cell (`pytorch-cpu`, 0.203 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 26.1x faster than the slowest successful cell (`pytorch-cpu`, 0.221 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 23.2x faster than the slowest successful cell (`pytorch-cpu`, 0.204 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`2x2,rhs=1`): `jax-cpu` is 21.4x faster than the slowest successful cell (`pytorch-cpu`, 0.163 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`2x2,rhs=1`): `tenferro-trace` is 10.5x faster than the slowest successful cell (`pytorch-cpu`, 0.163 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`4x4,rhs=1`): `jax-cpu` is 22.9x faster than the slowest successful cell (`pytorch-cpu`, 0.175 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`4x4,rhs=1`): `tenferro-trace` is 11.7x faster than the slowest successful cell (`pytorch-cpu`, 0.175 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`8x8,rhs=1`): `jax-cpu` is 16.8x faster than the slowest successful cell (`pytorch-cpu`, 0.166 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`8x8,rhs=1`): `tenferro-trace` is 10.9x faster than the slowest successful cell (`pytorch-cpu`, 0.166 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_jvp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 17.5x faster than the slowest successful cell (`pytorch-cpu`, 0.177 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_jvp` (f64, threads=4, shape=`2x2`): `tenferro-trace` is 11.2x faster than the slowest successful cell (`pytorch-cpu`, 0.177 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/qr` (f64, threads=4, shape=`2x2`): `tenferro-eager` is 11.1x faster than the slowest successful cell (`pytorch-cpu`, 0.036 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/qr` (f64, threads=4, shape=`2x2`): `tenferro-trace` is 10.2x faster than the slowest successful cell (`pytorch-cpu`, 0.036 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/qr` (f64, threads=4, shape=`4x4`): `tenferro-eager` is 15.6x faster than the slowest successful cell (`pytorch-cpu`, 0.053 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/qr` (f64, threads=4, shape=`4x4`): `tenferro-trace` is 19.2x faster than the slowest successful cell (`pytorch-cpu`, 0.053 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

### Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

No cell exceeded the conservative physical bound by more than 10x.
