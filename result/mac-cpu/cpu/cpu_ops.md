# CPU Benchmark Results

- Target profile: `mac-cpu`
- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`
- Benchmark commit: `b209ae155cfd415b2b0c69c17f67ece24b51fc35`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/mac-cpu/cpu/einsum/20261227_172237/cpu_ops_report.md`.


- Suite: `cpu/cpu_ops`
- Target profile: `mac-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/mac-cpu/cpu/einsum/20261227_172237/run.yaml`
- Timestamp: `2026-12-27T17:22:37.797451+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one CPU ops run under `data/results/mac-cpu/cpu/einsum/20261227_172237`.

- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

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


- CSV: `data/results/mac-cpu/cpu/einsum/20261227_172237/cpu_ops_t1_20261227_172237.csv`

### CPU Benchmark Items

Small rows use time/memory-bounded batches, normalized per operation. Tenferro eager/trace share a CPU execution scope outside timing. Eager primal and backward rows reuse a borrowed session entered before sampling. A backward row times the forward pass plus `EagerTensor::backward` run through that session's engine, one operation per sample; its gradients are checked against scalar references before timing, and accumulated gradients are cleared after every sample, outside timing. Raw JSONL records contain batch durations and operation counts.

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| batched | `batched_eigh` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.008 ± 0.000 | 0.007 ± 0.000 | 0.008 ± 0.001 | 0.016 ± 0.001 | - | - |
| batched | `batched_eigh` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.021 ± 0.000 | 0.021 ± 0.001 | 0.020 ± 0.001 | 0.043 ± 0.002 | - | - |
| batched | `batched_eigh` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.022 ± 0.001 | 0.021 ± 0.000 | 0.026 ± 0.002 | 0.037 ± 0.023 | - | - |
| batched | `batched_eigh` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.089 ± 0.004 | 0.085 ± 0.002 | 0.087 ± 0.005 | 0.113 ± 0.007 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.001 ± 0.000 | 0.002 ± 0.000 | 0.008 ± 0.001 | 0.076 ± 0.003 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.001 ± 0.000 | 0.002 ± 0.000 | 0.008 ± 0.001 | 0.096 ± 0.008 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `4x4xbatch1024 (native batch layout)` | - | 0.017 ± 0.004 | 0.014 ± 0.000 | 0.041 ± 0.006 | 0.103 ± 0.006 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.009 ± 0.002 | 0.096 ± 0.003 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.010 ± 0.001 | 0.092 ± 0.012 | - | - |
| batched | `batched_qr` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.005 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.003 | 0.012 ± 0.005 | - | - |
| batched | `batched_qr` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.013 ± 0.001 | 0.012 ± 0.000 | 0.018 ± 0.001 | 0.027 ± 0.002 | - | - |
| batched | `batched_qr` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.009 ± 0.000 | 0.007 ± 0.000 | 0.012 ± 0.001 | 0.020 ± 0.003 | - | - |
| batched | `batched_qr` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.025 ± 0.000 | 0.025 ± 0.001 | 0.037 ± 0.002 | 0.049 ± 0.003 | - | - |
| batched | `batched_solve` | f64 | 1 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.010 ± 0.001 | 0.009 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.010 ± 0.000 | 0.008 ± 0.000 | 0.016 ± 0.001 | 0.018 ± 0.009 | - | - |
| batched | `batched_solve` | f64 | 1 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.006 ± 0.000 | 0.005 ± 0.001 | 0.012 ± 0.002 | 0.011 ± 0.001 | - | - |
| batched | `batched_solve` | f64 | 1 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.014 ± 0.000 | 0.011 ± 0.000 | 0.024 ± 0.009 | 0.020 ± 0.001 | - | - |
| batched | `batched_svd` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.013 ± 0.000 | 0.012 ± 0.001 | 0.015 ± 0.001 | 0.041 ± 0.001 | - | - |
| batched | `batched_svd` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.040 ± 0.001 | 0.037 ± 0.001 | 0.044 ± 0.003 | 0.139 ± 0.006 | - | - |
| batched | `batched_svd` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.039 ± 0.001 | 0.034 ± 0.001 | 0.051 ± 0.034 | 0.075 ± 0.003 | - | - |
| batched | `batched_svd` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.148 ± 0.002 | 0.137 ± 0.002 | 0.174 ± 0.027 | 0.249 ± 0.022 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.015 ± 0.000 | 0.006 ± 0.000 | 0.050 ± 0.000 | 0.007 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.021 ± 0.004 | 0.006 ± 0.000 | 0.061 ± 0.011 | 0.010 ± 0.007 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.015 ± 0.000 | 0.006 ± 0.000 | 0.060 ± 0.005 | 0.013 ± 0.003 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.018 ± 0.004 | 0.008 ± 0.000 | 0.070 ± 0.001 | 0.026 ± 0.002 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.025 ± 0.001 | 0.023 ± 0.002 | 0.051 ± 0.005 | 0.014 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.050 ± 0.014 | 0.038 ± 0.001 | 0.055 ± 0.011 | 0.022 ± 0.005 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.026 ± 0.000 | 0.025 ± 0.002 | 0.045 ± 0.005 | 0.015 ± 0.004 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.040 ± 0.008 | 0.052 ± 0.001 | 0.061 ± 0.006 | 0.028 ± 0.003 | - | - |
| large | `eigh` | f64 | 1 | `64x64` | - | 0.310 ± 0.012 | 0.320 ± 0.236 | 0.304 ± 0.014 | 0.345 ± 0.011 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `256x256` | - | 14.909 ± 0.082 | 11.602 ± 7.352 | 6.257 ± 2.396 | 6.869 ± 0.370 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `512x512` | - | 77.114 ± 1.289 | 56.639 ± 4.505 | 31.787 ± 1.125 | 42.951 ± 5.107 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `256x256` | - | 9.558 ± 0.489 | 11.313 ± 1.164 | 5.370 ± 2.177 | 6.781 ± 0.158 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `512x512` | - | 46.696 ± 0.138 | 55.888 ± 0.731 | 27.339 ± 1.870 | 49.077 ± 4.227 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 1 | `256x256` | - | 11.215 ± 0.704 | 5.573 ± 2.366 | 3.348 ± 1.122 | 2.898 ± 0.102 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 1 | `512x512` | - | 72.454 ± 0.421 | 37.590 ± 0.684 | 14.640 ± 0.773 | 28.149 ± 2.795 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 1 | `256x256` | - | 9.790 ± 0.212 | 5.567 ± 0.082 | 1.605 ± 0.426 | 2.717 ± 0.077 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 1 | `512x512` | - | 65.981 ± 4.748 | 35.435 ± 2.855 | 8.708 ± 1.719 | 20.029 ± 0.463 | - | - |
| large | `grad_sum_matmul` | f64 | 1 | `64x64` | - | 0.022 ± 0.001 | 0.019 ± 0.001 | 0.010 ± 0.003 | 0.026 ± 0.004 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 1 | `64x64` | - | 0.065 ± 0.011 | 0.056 ± 0.007 | 0.046 ± 0.004 | 0.064 ± 0.011 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 1 | `256x256` | - | 14.113 ± 0.855 | 8.057 ± 2.154 | 2.778 ± 0.248 | 4.844 ± 0.226 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 1 | `512x512` | - | 101.860 ± 5.548 | 68.362 ± 14.122 | 16.658 ± 0.977 | 30.647 ± 1.641 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 1 | `256x256` | - | 11.617 ± 0.250 | 8.602 ± 0.610 | 3.850 ± 1.026 | 4.624 ± 0.212 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 1 | `512x512` | - | 82.554 ± 0.875 | 68.983 ± 3.786 | 14.817 ± 0.637 | 32.135 ± 0.982 | - | - |
| large | `grad_sum_solve_backward` | f64 | 1 | `64x64,rhs=1` | - | 0.044 ± 0.008 | 0.075 ± 0.003 | 0.069 ± 0.002 | 0.053 ± 0.012 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 1 | `256x256,rhs=1` | - | 1.098 ± 0.043 | 1.164 ± 0.699 | 0.494 ± 0.096 | 0.316 ± 0.018 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 1 | `512x512,rhs=1` | - | 6.632 ± 0.113 | 6.034 ± 0.468 | 1.917 ± 0.187 | 2.053 ± 2.098 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 1 | `256x256,rhs=1` | - | 0.589 ± 0.020 | 1.434 ± 0.467 | 0.631 ± 0.248 | 0.334 ± 0.014 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 1 | `512x512,rhs=1` | - | 3.435 ± 0.332 | 6.152 ± 0.358 | 3.104 ± 0.082 | 1.620 ± 0.098 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 1 | `64x64` | - | 0.531 ± 0.014 | 0.707 ± 0.202 | 0.492 ± 0.017 | 0.517 ± 0.081 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `256x256` | - | 25.875 ± 0.737 | 23.762 ± 5.563 | 14.049 ± 3.185 | 11.180 ± 0.411 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `512x512` | - | 198.948 ± 38.146 | 123.822 ± 3.299 | 61.260 ± 1.247 | 68.674 ± 0.821 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `256x256` | - | 13.609 ± 0.689 | 27.709 ± 2.947 | 9.689 ± 0.658 | 11.216 ± 2.020 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `512x512` | - | 88.585 ± 0.378 | 125.564 ± 4.433 | 55.625 ± 6.775 | 69.400 ± 1.656 | - | - |
| large | `matmul` | f64 | 1 | `128x128` | - | 0.110 ± 0.010 | 0.107 ± 0.015 | 0.028 ± 0.005 | 0.131 ± 0.005 | - | - |
| large | `matmul` | f64 | 1 | `256x256` | - | 0.892 ± 0.234 | 0.883 ± 0.283 | 0.185 ± 0.016 | 0.908 ± 0.050 | - | - |
| large | `matmul_rect` | f64 | 1 | `256x1024 * 1024x256` | - | 4.452 ± 1.612 | 3.331 ± 0.213 | 0.624 ± 0.041 | 3.661 ± 0.204 | - | - |
| large | `qr` | f64 | 1 | `64x64` | - | 0.072 ± 0.002 | 0.069 ± 0.061 | 0.071 ± 0.012 | 0.081 ± 0.002 | - | - |
| large | `solve` | f64 | 1 | `64x64,rhs=1` | - | 0.021 ± 0.001 | 0.019 ± 0.002 | 0.034 ± 0.007 | 0.034 ± 0.016 | - | - |
| large | `solve` | f64 | 1 | `64x64,rhs=16` | - | 0.030 ± 0.002 | 0.024 ± 0.001 | 0.041 ± 0.002 | 0.110 ± 0.050 | - | - |
| large | `solve` | f64 | 1 | `64x64,rhs=64` | - | 0.058 ± 0.004 | 0.127 ± 0.001 | 0.104 ± 0.054 | 0.300 ± 0.132 | - | - |
| large | `svd` | f64 | 1 | `64x64` | - | 0.467 ± 0.005 | 0.459 ± 0.160 | 0.399 ± 0.089 | 0.453 ± 0.014 | - | - |
| small | `eigh` | f64 | 1 | `2x2` | - | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.004 ± 0.000 | 0.007 ± 0.001 | - | - |
| small | `eigh` | f64 | 1 | `4x4` | - | 0.004 ± 0.000 | 0.003 ± 0.000 | 0.005 ± 0.001 | 0.009 ± 0.002 | - | - |
| small | `eigh` | f64 | 1 | `8x8` | - | 0.007 ± 0.000 | 0.008 ± 0.002 | 0.008 ± 0.001 | 0.013 ± 0.002 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 1 | `2x2` | - | 0.001 ± 0.000 | 0.004 ± 0.000 | 0.008 ± 0.000 | 0.067 ± 0.011 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 1 | `4x4` | - | 0.001 ± 0.000 | 0.004 ± 0.000 | 0.008 ± 0.000 | 0.088 ± 0.045 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 1 | `8x8` | - | 0.001 ± 0.000 | 0.006 ± 0.001 | 0.009 ± 0.001 | 0.097 ± 0.009 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `2x2` | - | 0.027 ± 0.001 | 0.015 ± 0.002 | 0.075 ± 0.035 | 0.007 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `4x4` | - | 0.029 ± 0.000 | 0.017 ± 0.000 | 0.073 ± 0.002 | 0.009 ± 0.001 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `8x8` | - | 0.036 ± 0.001 | 0.025 ± 0.011 | 0.087 ± 0.011 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `2x2` | - | 0.025 ± 0.002 | 0.014 ± 0.000 | 0.070 ± 0.037 | 0.007 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `4x4` | - | 0.025 ± 0.001 | 0.016 ± 0.001 | 0.060 ± 0.004 | 0.009 ± 0.001 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `8x8` | - | 0.028 ± 0.001 | 0.022 ± 0.013 | 0.075 ± 0.001 | 0.013 ± 0.001 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 1 | `2x2` | - | 0.058 ± 0.002 | 0.016 ± 0.000 | 0.125 ± 0.048 | 0.007 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 1 | `4x4` | - | 0.056 ± 0.001 | 0.022 ± 0.027 | 0.096 ± 0.004 | 0.008 ± 0.005 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 1 | `8x8` | - | 0.059 ± 0.001 | 0.022 ± 0.005 | 0.112 ± 0.004 | 0.005 ± 0.001 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 1 | `2x2` | - | 0.050 ± 0.003 | 0.014 ± 0.001 | 0.084 ± 0.036 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 1 | `4x4` | - | 0.053 ± 0.009 | 0.020 ± 0.002 | 0.081 ± 0.015 | 0.008 ± 0.001 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 1 | `8x8` | - | 0.047 ± 0.002 | 0.021 ± 0.006 | 0.086 ± 0.009 | 0.009 ± 0.005 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 1 | `2x2` | - | 0.015 ± 0.001 | 0.005 ± 0.000 | 0.025 ± 0.002 | 0.007 ± 0.000 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 1 | `4x4` | - | 0.014 ± 0.004 | 0.005 ± 0.000 | 0.024 ± 0.002 | 0.008 ± 0.001 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 1 | `8x8` | - | 0.015 ± 0.004 | 0.007 ± 0.004 | 0.030 ± 0.003 | 0.012 ± 0.006 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 1 | `2x2` | - | 0.054 ± 0.002 | 0.023 ± 0.003 | 0.085 ± 0.005 | 0.007 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 1 | `4x4` | - | 0.076 ± 0.023 | 0.023 ± 0.001 | 0.080 ± 0.006 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 1 | `8x8` | - | 0.058 ± 0.002 | 0.026 ± 0.001 | 0.089 ± 0.006 | 0.010 ± 0.005 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 1 | `2x2` | - | 0.052 ± 0.002 | 0.025 ± 0.001 | 0.085 ± 0.014 | 0.008 ± 0.001 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 1 | `4x4` | - | 0.050 ± 0.001 | 0.025 ± 0.001 | 0.078 ± 0.007 | 0.009 ± 0.001 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 1 | `8x8` | - | 0.054 ± 0.002 | 0.027 ± 0.001 | 0.089 ± 0.007 | 0.005 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 1 | `2x2,rhs=1` | - | 0.027 ± 0.006 | 0.023 ± 0.009 | 0.038 ± 0.002 | 0.009 ± 0.001 | - | - |
| small | `grad_sum_solve_backward` | f64 | 1 | `4x4,rhs=1` | - | 0.024 ± 0.003 | 0.016 ± 0.000 | 0.038 ± 0.003 | 0.010 ± 0.001 | - | - |
| small | `grad_sum_solve_backward` | f64 | 1 | `8x8,rhs=1` | - | 0.022 ± 0.001 | 0.027 ± 0.010 | 0.044 ± 0.004 | 0.011 ± 0.003 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 1 | `2x2,rhs=1` | - | 0.025 ± 0.001 | 0.010 ± 0.000 | 0.161 ± 0.019 | 0.007 ± 0.001 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 1 | `4x4,rhs=1` | - | 0.026 ± 0.002 | 0.011 ± 0.009 | 0.168 ± 0.021 | 0.008 ± 0.006 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 1 | `8x8,rhs=1` | - | 0.026 ± 0.001 | 0.012 ± 0.003 | 0.160 ± 0.014 | 0.008 ± 0.001 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 1 | `2x2,rhs=1` | - | 0.023 ± 0.000 | 0.011 ± 0.001 | 0.079 ± 0.002 | 0.010 ± 0.001 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 1 | `4x4,rhs=1` | - | 0.024 ± 0.001 | 0.013 ± 0.004 | 0.085 ± 0.007 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 1 | `8x8,rhs=1` | - | 0.023 ± 0.015 | 0.017 ± 0.022 | 0.071 ± 0.002 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 1 | `2x2` | - | 0.025 ± 0.033 | 0.010 ± 0.007 | 0.030 ± 0.002 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 1 | `4x4` | - | 0.022 ± 0.002 | 0.013 ± 0.000 | 0.035 ± 0.001 | 0.013 ± 0.001 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 1 | `8x8` | - | 0.027 ± 0.000 | 0.022 ± 0.003 | 0.042 ± 0.003 | 0.025 ± 0.010 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `2x2` | - | 0.025 ± 0.001 | 0.016 ± 0.017 | 0.091 ± 0.002 | 0.010 ± 0.001 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `4x4` | - | 0.030 ± 0.001 | 0.013 ± 0.001 | 0.094 ± 0.004 | 0.012 ± 0.002 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `8x8` | - | 0.040 ± 0.001 | 0.047 ± 0.039 | 0.119 ± 0.010 | 0.018 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `2x2` | - | 0.022 ± 0.001 | 0.011 ± 0.001 | 0.082 ± 0.029 | 0.012 ± 0.007 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `4x4` | - | 0.023 ± 0.003 | 0.013 ± 0.000 | 0.068 ± 0.013 | 0.013 ± 0.001 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `8x8` | - | 0.029 ± 0.001 | 0.021 ± 0.020 | 0.075 ± 0.008 | 0.018 ± 0.001 | - | - |
| small | `matmul` | f64 | 1 | `2x2` | - | 0.001 ± 0.000 | 0.002 ± 0.000 | 0.001 ± 0.000 | 0.005 ± 0.001 | - | - |
| small | `matmul` | f64 | 1 | `32x32` | - | 0.004 ± 0.003 | 0.004 ± 0.000 | 0.002 ± 0.001 | 0.010 ± 0.007 | - | - |
| small | `matmul` | f64 | 1 | `4x4` | - | 0.001 ± 0.000 | 0.002 ± 0.000 | 0.001 ± 0.000 | 0.006 ± 0.003 | - | - |
| small | `matmul` | f64 | 1 | `64x64` | - | 0.020 ± 0.001 | 0.018 ± 0.001 | 0.007 ± 0.001 | 0.023 ± 0.001 | - | - |
| small | `matmul` | f64 | 1 | `8x8` | - | 0.001 ± 0.000 | 0.002 ± 0.000 | 0.001 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `qr` | f64 | 1 | `2x2` | - | 0.005 ± 0.002 | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.006 ± 0.001 | - | - |
| small | `qr` | f64 | 1 | `4x4` | - | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.008 ± 0.000 | - | - |
| small | `qr` | f64 | 1 | `8x8` | - | 0.004 ± 0.000 | 0.003 ± 0.001 | 0.004 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `2x2,rhs=1` | - | 0.003 ± 0.001 | 0.002 ± 0.000 | 0.008 ± 0.000 | 0.005 ± 0.001 | - | - |
| small | `solve` | f64 | 1 | `2x2,rhs=4` | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.008 ± 0.001 | 0.006 ± 0.001 | - | - |
| small | `solve` | f64 | 1 | `4x4,rhs=1` | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.009 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `4x4,rhs=4` | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.008 ± 0.001 | 0.006 ± 0.001 | - | - |
| small | `solve` | f64 | 1 | `8x8,rhs=1` | - | 0.003 ± 0.000 | 0.003 ± 0.001 | 0.009 ± 0.002 | 0.006 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `8x8,rhs=4` | - | 0.003 ± 0.000 | 0.003 ± 0.001 | 0.009 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `svd` | f64 | 1 | `2x2` | - | 0.004 ± 0.000 | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.011 ± 0.001 | - | - |
| small | `svd` | f64 | 1 | `4x4` | - | 0.005 ± 0.000 | 0.005 ± 0.000 | 0.008 ± 0.001 | 0.013 ± 0.001 | - | - |
| small | `svd` | f64 | 1 | `8x8` | - | 0.010 ± 0.000 | 0.009 ± 0.001 | 0.015 ± 0.002 | 0.020 ± 0.002 | - | - |

### Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch16 (native batch layout)`): `tenferro-eager` is 59.0x faster than the slowest successful cell (`jax-cpu`, 0.076 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch16 (native batch layout)`): `tenferro-trace` is 40.5x faster than the slowest successful cell (`jax-cpu`, 0.076 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch64 (native batch layout)`): `pytorch-cpu` is 11.3x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch64 (native batch layout)`): `tenferro-eager` is 68.9x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch64 (native batch layout)`): `tenferro-trace` is 48.1x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch16 (native batch layout)`): `pytorch-cpu` is 10.2x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch16 (native batch layout)`): `tenferro-eager` is 59.0x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch16 (native batch layout)`): `tenferro-trace` is 45.6x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch64 (native batch layout)`): `tenferro-eager` is 43.1x faster than the slowest successful cell (`jax-cpu`, 0.092 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch64 (native batch layout)`): `tenferro-trace` is 34.7x faster than the slowest successful cell (`jax-cpu`, 0.092 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`2x2`): `tenferro-eager` is 48.9x faster than the slowest successful cell (`jax-cpu`, 0.067 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`2x2`): `tenferro-trace` is 16.4x faster than the slowest successful cell (`jax-cpu`, 0.067 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`4x4`): `pytorch-cpu` is 11.4x faster than the slowest successful cell (`jax-cpu`, 0.088 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`4x4`): `tenferro-eager` is 66.5x faster than the slowest successful cell (`jax-cpu`, 0.088 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`4x4`): `tenferro-trace` is 22.5x faster than the slowest successful cell (`jax-cpu`, 0.088 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`8x8`): `pytorch-cpu` is 10.5x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`8x8`): `tenferro-eager` is 65.6x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`8x8`): `tenferro-trace` is 17.4x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_eigh_jvp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 11.3x faster than the slowest successful cell (`pytorch-cpu`, 0.075 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_eigh_vjp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 10.3x faster than the slowest successful cell (`pytorch-cpu`, 0.070 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 17.0x faster than the slowest successful cell (`pytorch-cpu`, 0.125 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=1, shape=`4x4`): `jax-cpu` is 12.1x faster than the slowest successful cell (`pytorch-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=1, shape=`8x8`): `jax-cpu` is 20.8x faster than the slowest successful cell (`pytorch-cpu`, 0.112 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 10.9x faster than the slowest successful cell (`pytorch-cpu`, 0.084 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 11.4x faster than the slowest successful cell (`pytorch-cpu`, 0.085 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 11.1x faster than the slowest successful cell (`pytorch-cpu`, 0.085 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=1, shape=`8x8`): `jax-cpu` is 17.1x faster than the slowest successful cell (`pytorch-cpu`, 0.089 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`2x2,rhs=1`): `jax-cpu` is 22.1x faster than the slowest successful cell (`pytorch-cpu`, 0.161 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`2x2,rhs=1`): `tenferro-trace` is 16.1x faster than the slowest successful cell (`pytorch-cpu`, 0.161 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`4x4,rhs=1`): `jax-cpu` is 20.6x faster than the slowest successful cell (`pytorch-cpu`, 0.168 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`4x4,rhs=1`): `tenferro-trace` is 15.8x faster than the slowest successful cell (`pytorch-cpu`, 0.168 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`8x8,rhs=1`): `jax-cpu` is 20.6x faster than the slowest successful cell (`pytorch-cpu`, 0.160 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`8x8,rhs=1`): `tenferro-trace` is 13.8x faster than the slowest successful cell (`pytorch-cpu`, 0.160 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_vjp` (f64, threads=1, shape=`4x4,rhs=1`): `jax-cpu` is 10.7x faster than the slowest successful cell (`pytorch-cpu`, 0.085 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

### Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

No cell exceeded the conservative physical bound by more than 10x.

## Threads: 4

Source report: `data/results/mac-cpu/cpu/einsum/20261227_175856/cpu_ops_report.md`.


- Suite: `cpu/cpu_ops`
- Target profile: `mac-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/mac-cpu/cpu/einsum/20261227_175856/run.yaml`
- Timestamp: `2026-12-27T17:58:56.427449+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one CPU ops run under `data/results/mac-cpu/cpu/einsum/20261227_175856`.

- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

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


- CSV: `data/results/mac-cpu/cpu/einsum/20261227_175856/cpu_ops_t4_20261227_175856.csv`

### CPU Benchmark Items

Small rows use time/memory-bounded batches, normalized per operation. Tenferro eager/trace share a CPU execution scope outside timing. Eager primal and backward rows reuse a borrowed session entered before sampling. A backward row times the forward pass plus `EagerTensor::backward` run through that session's engine, one operation per sample; its gradients are checked against scalar references before timing, and accumulated gradients are cleared after every sample, outside timing. Raw JSONL records contain batch durations and operation counts.

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| batched | `batched_eigh` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.007 ± 0.000 | 0.007 ± 0.000 | 0.008 ± 0.000 | 0.015 ± 0.001 | - | - |
| batched | `batched_eigh` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.021 ± 0.000 | 0.021 ± 0.000 | 0.027 ± 0.018 | 0.069 ± 0.001 | - | - |
| batched | `batched_eigh` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.022 ± 0.000 | 0.022 ± 0.000 | 0.024 ± 0.000 | 0.031 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.081 ± 0.001 | 0.081 ± 0.001 | 0.082 ± 0.003 | 0.122 ± 0.002 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.001 ± 0.000 | 0.002 ± 0.000 | 0.008 ± 0.001 | 0.074 ± 0.002 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.001 ± 0.000 | 0.002 ± 0.000 | 0.009 ± 0.003 | 0.086 ± 0.002 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `4x4xbatch1024 (native batch layout)` | - | 0.013 ± 0.000 | 0.014 ± 0.001 | 0.097 ± 0.047 | 0.255 ± 0.023 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.008 ± 0.001 | 0.086 ± 0.004 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.010 ± 0.000 | 0.073 ± 0.002 | - | - |
| batched | `batched_qr` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.005 ± 0.000 | 0.005 ± 0.000 | 0.051 ± 0.001 | 0.013 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.012 ± 0.000 | 0.012 ± 0.000 | 0.072 ± 0.037 | 0.027 ± 0.001 | - | - |
| batched | `batched_qr` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.008 ± 0.000 | 0.008 ± 0.001 | 0.046 ± 0.002 | 0.018 ± 0.001 | - | - |
| batched | `batched_qr` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.024 ± 0.000 | 0.023 ± 0.000 | 0.067 ± 0.007 | 0.076 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 4 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.045 ± 0.001 | 0.009 ± 0.002 | - | - |
| batched | `batched_solve` | f64 | 4 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.010 ± 0.000 | 0.008 ± 0.000 | 0.044 ± 0.002 | 0.033 ± 0.011 | - | - |
| batched | `batched_solve` | f64 | 4 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.006 ± 0.000 | 0.005 ± 0.000 | 0.043 ± 0.003 | 0.011 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 4 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.013 ± 0.003 | 0.011 ± 0.000 | 0.053 ± 0.002 | 0.043 ± 0.020 | - | - |
| batched | `batched_svd` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.013 ± 0.000 | 0.011 ± 0.000 | 0.015 ± 0.001 | 0.042 ± 0.002 | - | - |
| batched | `batched_svd` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.041 ± 0.001 | 0.035 ± 0.000 | 0.042 ± 0.002 | 0.138 ± 0.011 | - | - |
| batched | `batched_svd` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.037 ± 0.002 | 0.034 ± 0.000 | 0.045 ± 0.003 | 0.071 ± 0.003 | - | - |
| batched | `batched_svd` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.140 ± 0.001 | 0.131 ± 0.002 | 0.165 ± 0.035 | 0.269 ± 0.003 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.015 ± 0.000 | 0.006 ± 0.000 | 0.056 ± 0.002 | 0.007 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.016 ± 0.001 | 0.006 ± 0.000 | 0.057 ± 0.003 | 0.009 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.016 ± 0.000 | 0.006 ± 0.000 | 0.057 ± 0.001 | 0.031 ± 0.003 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.018 ± 0.000 | 0.009 ± 0.000 | 0.062 ± 0.003 | 0.084 ± 0.020 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.025 ± 0.001 | 0.023 ± 0.001 | 0.080 ± 0.004 | 0.014 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.031 ± 0.000 | 0.036 ± 0.000 | 0.104 ± 0.087 | 0.045 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.026 ± 0.000 | 0.026 ± 0.001 | 0.087 ± 0.008 | 0.029 ± 0.006 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.036 ± 0.001 | 0.055 ± 0.005 | 0.105 ± 0.003 | 0.061 ± 0.002 | - | - |
| large | `eigh` | f64 | 4 | `64x64` | - | 0.306 ± 0.001 | 0.318 ± 0.009 | 0.311 ± 0.009 | 0.347 ± 0.017 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `256x256` | - | 14.129 ± 0.336 | 9.893 ± 5.370 | 5.775 ± 0.094 | 6.320 ± 0.121 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `512x512` | - | 80.292 ± 13.832 | 51.910 ± 0.933 | 32.201 ± 0.746 | 36.025 ± 0.676 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `256x256` | - | 7.874 ± 0.203 | 9.579 ± 0.035 | 5.289 ± 0.028 | 6.409 ± 0.099 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `512x512` | - | 40.692 ± 0.256 | 51.525 ± 0.939 | 28.982 ± 0.535 | 36.111 ± 0.212 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 4 | `256x256` | - | 9.818 ± 0.125 | 5.878 ± 0.075 | 3.271 ± 0.136 | 2.591 ± 0.090 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 4 | `512x512` | - | 54.196 ± 4.088 | 31.008 ± 3.377 | 18.231 ± 0.350 | 14.392 ± 0.317 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 4 | `256x256` | - | 8.505 ± 0.128 | 5.833 ± 0.107 | 2.330 ± 0.769 | 2.787 ± 0.977 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 4 | `512x512` | - | 49.014 ± 1.394 | 30.490 ± 2.054 | 10.855 ± 0.607 | 18.539 ± 3.630 | - | - |
| large | `grad_sum_matmul` | f64 | 4 | `64x64` | - | 0.036 ± 0.003 | 0.030 ± 0.002 | 0.010 ± 0.001 | 0.037 ± 0.012 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 4 | `64x64` | - | 0.074 ± 0.002 | 0.074 ± 0.001 | 0.045 ± 0.002 | 0.105 ± 0.003 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 4 | `256x256` | - | 12.499 ± 3.152 | 7.891 ± 0.077 | 3.450 ± 0.076 | 4.664 ± 0.457 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 4 | `512x512` | - | 80.225 ± 10.823 | 48.913 ± 2.212 | 21.137 ± 8.662 | 23.341 ± 0.267 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 4 | `256x256` | - | 10.098 ± 0.085 | 7.789 ± 1.034 | 3.328 ± 0.058 | 4.071 ± 0.081 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 4 | `512x512` | - | 75.130 ± 13.223 | 48.383 ± 0.340 | 24.118 ± 8.587 | 23.516 ± 0.861 | - | - |
| large | `grad_sum_solve_backward` | f64 | 4 | `64x64,rhs=1` | - | 0.042 ± 0.001 | 0.075 ± 0.002 | 0.070 ± 0.001 | 0.069 ± 0.002 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 4 | `256x256,rhs=1` | - | 1.972 ± 0.156 | 1.832 ± 0.137 | 0.608 ± 0.028 | 0.359 ± 0.003 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 4 | `512x512,rhs=1` | - | 8.063 ± 0.196 | 7.996 ± 0.662 | 2.502 ± 0.083 | 3.630 ± 2.130 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 4 | `256x256,rhs=1` | - | 1.052 ± 0.021 | 1.914 ± 0.480 | 0.755 ± 0.018 | 0.408 ± 0.013 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 4 | `512x512,rhs=1` | - | 4.039 ± 0.199 | 8.043 ± 0.114 | 3.696 ± 0.125 | 4.126 ± 2.343 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 4 | `64x64` | - | 0.680 ± 0.015 | 0.820 ± 0.049 | 0.456 ± 0.011 | 0.510 ± 0.007 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `256x256` | - | 24.261 ± 0.412 | 18.963 ± 0.367 | 10.741 ± 0.187 | 10.625 ± 0.178 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `512x512` | - | 154.012 ± 3.770 | 141.093 ± 4.421 | 62.116 ± 4.019 | 61.767 ± 2.439 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `256x256` | - | 13.193 ± 0.670 | 18.695 ± 0.448 | 9.167 ± 0.038 | 10.629 ± 0.095 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `512x512` | - | 93.705 ± 11.157 | 114.687 ± 5.117 | 70.445 ± 8.935 | 62.335 ± 1.822 | - | - |
| large | `matmul` | f64 | 4 | `128x128` | - | 0.152 ± 0.004 | 0.145 ± 0.007 | 0.027 ± 0.002 | 0.180 ± 0.006 | - | - |
| large | `matmul` | f64 | 4 | `256x256` | - | 0.655 ± 0.017 | 0.636 ± 0.003 | 0.183 ± 0.005 | 0.670 ± 0.018 | - | - |
| large | `matmul_rect` | f64 | 4 | `256x1024 * 1024x256` | - | 2.352 ± 0.044 | 2.343 ± 0.053 | 0.682 ± 0.076 | 2.394 ± 0.059 | - | - |
| large | `qr` | f64 | 4 | `64x64` | - | 0.068 ± 0.003 | 0.068 ± 0.000 | 0.096 ± 0.006 | 0.098 ± 0.002 | - | - |
| large | `solve` | f64 | 4 | `64x64,rhs=1` | - | 0.020 ± 0.000 | 0.019 ± 0.001 | 0.032 ± 0.016 | 0.063 ± 0.002 | - | - |
| large | `solve` | f64 | 4 | `64x64,rhs=16` | - | 0.028 ± 0.000 | 0.024 ± 0.001 | 0.040 ± 0.002 | 0.092 ± 0.008 | - | - |
| large | `solve` | f64 | 4 | `64x64,rhs=64` | - | 0.056 ± 0.000 | 0.040 ± 0.000 | 0.079 ± 0.005 | 0.227 ± 0.026 | - | - |
| large | `svd` | f64 | 4 | `64x64` | - | 0.445 ± 0.010 | 0.450 ± 0.021 | 0.426 ± 0.038 | 0.456 ± 0.017 | - | - |
| small | `eigh` | f64 | 4 | `2x2` | - | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `eigh` | f64 | 4 | `4x4` | - | 0.004 ± 0.000 | 0.003 ± 0.000 | 0.005 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `eigh` | f64 | 4 | `8x8` | - | 0.007 ± 0.000 | 0.008 ± 0.003 | 0.009 ± 0.000 | 0.013 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 4 | `2x2` | - | 0.002 ± 0.001 | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.072 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 4 | `4x4` | - | 0.001 ± 0.000 | 0.004 ± 0.000 | 0.008 ± 0.000 | 0.082 ± 0.062 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 4 | `8x8` | - | 0.001 ± 0.000 | 0.004 ± 0.001 | 0.009 ± 0.000 | 0.085 ± 0.002 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `2x2` | - | 0.027 ± 0.009 | 0.015 ± 0.000 | 0.070 ± 0.012 | 0.007 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `4x4` | - | 0.029 ± 0.000 | 0.017 ± 0.000 | 0.072 ± 0.003 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `8x8` | - | 0.036 ± 0.000 | 0.023 ± 0.000 | 0.083 ± 0.004 | 0.023 ± 0.008 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `2x2` | - | 0.023 ± 0.000 | 0.014 ± 0.000 | 0.060 ± 0.003 | 0.007 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `4x4` | - | 0.024 ± 0.001 | 0.016 ± 0.000 | 0.062 ± 0.002 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `8x8` | - | 0.027 ± 0.000 | 0.021 ± 0.001 | 0.074 ± 0.002 | 0.022 ± 0.007 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 4 | `2x2` | - | 0.056 ± 0.000 | 0.016 ± 0.000 | 0.319 ± 0.121 | 0.007 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 4 | `4x4` | - | 0.056 ± 0.001 | 0.016 ± 0.000 | 0.338 ± 0.042 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 4 | `8x8` | - | 0.059 ± 0.003 | 0.017 ± 0.000 | 0.359 ± 0.061 | 0.015 ± 0.003 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 4 | `2x2` | - | 0.048 ± 0.000 | 0.015 ± 0.000 | 0.264 ± 0.027 | 0.008 ± 0.001 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 4 | `4x4` | - | 0.049 ± 0.000 | 0.016 ± 0.001 | 0.250 ± 0.030 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 4 | `8x8` | - | 0.051 ± 0.004 | 0.017 ± 0.000 | 0.258 ± 0.009 | 0.015 ± 0.001 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 4 | `2x2` | - | 0.048 ± 0.013 | 0.005 ± 0.000 | 0.028 ± 0.031 | 0.007 ± 0.000 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 4 | `4x4` | - | 0.014 ± 0.000 | 0.005 ± 0.000 | 0.024 ± 0.000 | 0.010 ± 0.002 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 4 | `8x8` | - | 0.015 ± 0.000 | 0.006 ± 0.000 | 0.030 ± 0.000 | 0.013 ± 0.014 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 4 | `2x2` | - | 0.053 ± 0.002 | 0.023 ± 0.001 | 0.150 ± 0.042 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 4 | `4x4` | - | 0.053 ± 0.004 | 0.024 ± 0.000 | 0.238 ± 0.117 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 4 | `8x8` | - | 0.057 ± 0.004 | 0.027 ± 0.001 | 0.144 ± 0.013 | 0.015 ± 0.001 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 4 | `2x2` | - | 0.049 ± 0.000 | 0.024 ± 0.006 | 0.152 ± 0.035 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 4 | `4x4` | - | 0.051 ± 0.004 | 0.025 ± 0.000 | 0.146 ± 0.012 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 4 | `8x8` | - | 0.052 ± 0.000 | 0.027 ± 0.001 | 0.141 ± 0.012 | 0.015 ± 0.001 | - | - |
| small | `grad_sum_solve_backward` | f64 | 4 | `2x2,rhs=1` | - | 0.024 ± 0.002 | 0.015 ± 0.000 | 0.038 ± 0.001 | 0.009 ± 0.001 | - | - |
| small | `grad_sum_solve_backward` | f64 | 4 | `4x4,rhs=1` | - | 0.022 ± 0.001 | 0.016 ± 0.000 | 0.041 ± 0.004 | 0.010 ± 0.001 | - | - |
| small | `grad_sum_solve_backward` | f64 | 4 | `8x8,rhs=1` | - | 0.022 ± 0.000 | 0.018 ± 0.004 | 0.041 ± 0.001 | 0.014 ± 0.031 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 4 | `2x2,rhs=1` | - | 0.025 ± 0.000 | 0.010 ± 0.000 | 0.170 ± 0.014 | 0.011 ± 0.008 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 4 | `4x4,rhs=1` | - | 0.025 ± 0.000 | 0.010 ± 0.000 | 0.175 ± 0.055 | 0.007 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 4 | `8x8,rhs=1` | - | 0.026 ± 0.000 | 0.011 ± 0.000 | 0.165 ± 0.020 | 0.008 ± 0.001 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 4 | `2x2,rhs=1` | - | 0.022 ± 0.002 | 0.011 ± 0.000 | 0.081 ± 0.005 | 0.010 ± 0.007 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 4 | `4x4,rhs=1` | - | 0.022 ± 0.001 | 0.011 ± 0.000 | 0.082 ± 0.006 | 0.008 ± 0.004 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 4 | `8x8,rhs=1` | - | 0.024 ± 0.001 | 0.012 ± 0.001 | 0.080 ± 0.002 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 4 | `2x2` | - | 0.061 ± 0.014 | 0.010 ± 0.000 | 0.029 ± 0.001 | 0.011 ± 0.001 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 4 | `4x4` | - | 0.023 ± 0.000 | 0.013 ± 0.000 | 0.034 ± 0.001 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 4 | `8x8` | - | 0.028 ± 0.001 | 0.022 ± 0.001 | 0.042 ± 0.001 | 0.040 ± 0.023 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `2x2` | - | 0.025 ± 0.004 | 0.010 ± 0.000 | 0.092 ± 0.004 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `4x4` | - | 0.028 ± 0.000 | 0.013 ± 0.002 | 0.110 ± 0.026 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `8x8` | - | 0.038 ± 0.001 | 0.022 ± 0.004 | 0.114 ± 0.002 | 0.045 ± 0.001 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `2x2` | - | 0.021 ± 0.001 | 0.010 ± 0.000 | 0.072 ± 0.028 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `4x4` | - | 0.022 ± 0.000 | 0.013 ± 0.000 | 0.074 ± 0.029 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `8x8` | - | 0.027 ± 0.000 | 0.022 ± 0.000 | 0.074 ± 0.002 | 0.045 ± 0.001 | - | - |
| small | `matmul` | f64 | 4 | `2x2` | - | 0.001 ± 0.000 | 0.002 ± 0.000 | 0.001 ± 0.000 | 0.005 ± 0.000 | - | - |
| small | `matmul` | f64 | 4 | `32x32` | - | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.002 ± 0.000 | 0.015 ± 0.004 | - | - |
| small | `matmul` | f64 | 4 | `4x4` | - | 0.001 ± 0.000 | 0.002 ± 0.000 | 0.001 ± 0.001 | 0.006 ± 0.000 | - | - |
| small | `matmul` | f64 | 4 | `64x64` | - | 0.044 ± 0.005 | 0.019 ± 0.003 | 0.007 ± 0.000 | 0.054 ± 0.002 | - | - |
| small | `matmul` | f64 | 4 | `8x8` | - | 0.001 ± 0.000 | 0.002 ± 0.000 | 0.001 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `qr` | f64 | 4 | `2x2` | - | 0.003 ± 0.002 | 0.002 ± 0.000 | 0.046 ± 0.001 | 0.007 ± 0.000 | - | - |
| small | `qr` | f64 | 4 | `4x4` | - | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.045 ± 0.016 | 0.008 ± 0.000 | - | - |
| small | `qr` | f64 | 4 | `8x8` | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.051 ± 0.002 | 0.008 ± 0.001 | - | - |
| small | `solve` | f64 | 4 | `2x2,rhs=1` | - | 0.003 ± 0.002 | 0.003 ± 0.000 | 0.008 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `2x2,rhs=4` | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.008 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `4x4,rhs=1` | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.008 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `4x4,rhs=4` | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.008 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `8x8,rhs=1` | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.008 ± 0.002 | 0.006 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `8x8,rhs=4` | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.009 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `svd` | f64 | 4 | `2x2` | - | 0.004 ± 0.000 | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `svd` | f64 | 4 | `4x4` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.008 ± 0.001 | 0.015 ± 0.006 | - | - |
| small | `svd` | f64 | 4 | `8x8` | - | 0.010 ± 0.000 | 0.012 ± 0.002 | 0.015 ± 0.000 | 0.021 ± 0.001 | - | - |

### Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch16 (native batch layout)`): `tenferro-eager` is 52.2x faster than the slowest successful cell (`jax-cpu`, 0.074 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch16 (native batch layout)`): `tenferro-trace` is 38.6x faster than the slowest successful cell (`jax-cpu`, 0.074 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch64 (native batch layout)`): `tenferro-eager` is 59.9x faster than the slowest successful cell (`jax-cpu`, 0.086 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch64 (native batch layout)`): `tenferro-trace` is 42.4x faster than the slowest successful cell (`jax-cpu`, 0.086 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch1024 (native batch layout)`): `tenferro-eager` is 19.1x faster than the slowest successful cell (`jax-cpu`, 0.255 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch1024 (native batch layout)`): `tenferro-trace` is 18.6x faster than the slowest successful cell (`jax-cpu`, 0.255 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch16 (native batch layout)`): `pytorch-cpu` is 10.2x faster than the slowest successful cell (`jax-cpu`, 0.086 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch16 (native batch layout)`): `tenferro-eager` is 54.6x faster than the slowest successful cell (`jax-cpu`, 0.086 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch16 (native batch layout)`): `tenferro-trace` is 41.1x faster than the slowest successful cell (`jax-cpu`, 0.086 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch64 (native batch layout)`): `tenferro-eager` is 33.5x faster than the slowest successful cell (`jax-cpu`, 0.073 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch64 (native batch layout)`): `tenferro-trace` is 27.8x faster than the slowest successful cell (`jax-cpu`, 0.073 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_qr` (f64, threads=4, shape=`2x2xbatch16 (native batch layout)`): `tenferro-eager` is 10.1x faster than the slowest successful cell (`pytorch-cpu`, 0.051 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_qr` (f64, threads=4, shape=`2x2xbatch16 (native batch layout)`): `tenferro-trace` is 11.3x faster than the slowest successful cell (`pytorch-cpu`, 0.051 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_solve` (f64, threads=4, shape=`2x2xbatch16 (native batch layout),rhs=1`): `tenferro-trace` is 11.3x faster than the slowest successful cell (`pytorch-cpu`, 0.045 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`2x2`): `tenferro-eager` is 37.7x faster than the slowest successful cell (`jax-cpu`, 0.072 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`2x2`): `tenferro-trace` is 18.1x faster than the slowest successful cell (`jax-cpu`, 0.072 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`4x4`): `pytorch-cpu` is 10.6x faster than the slowest successful cell (`jax-cpu`, 0.082 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`4x4`): `tenferro-eager` is 61.4x faster than the slowest successful cell (`jax-cpu`, 0.082 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`4x4`): `tenferro-trace` is 20.5x faster than the slowest successful cell (`jax-cpu`, 0.082 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`8x8`): `tenferro-eager` is 60.0x faster than the slowest successful cell (`jax-cpu`, 0.085 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`8x8`): `tenferro-trace` is 20.4x faster than the slowest successful cell (`jax-cpu`, 0.085 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_eigh_jvp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 10.3x faster than the slowest successful cell (`pytorch-cpu`, 0.070 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 42.9x faster than the slowest successful cell (`pytorch-cpu`, 0.319 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`2x2`): `tenferro-trace` is 20.3x faster than the slowest successful cell (`pytorch-cpu`, 0.319 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 39.9x faster than the slowest successful cell (`pytorch-cpu`, 0.338 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`4x4`): `tenferro-trace` is 20.8x faster than the slowest successful cell (`pytorch-cpu`, 0.338 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`8x8`): `jax-cpu` is 24.4x faster than the slowest successful cell (`pytorch-cpu`, 0.359 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`8x8`): `tenferro-trace` is 20.6x faster than the slowest successful cell (`pytorch-cpu`, 0.359 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 33.6x faster than the slowest successful cell (`pytorch-cpu`, 0.264 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=4, shape=`2x2`): `tenferro-trace` is 17.7x faster than the slowest successful cell (`pytorch-cpu`, 0.264 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 28.6x faster than the slowest successful cell (`pytorch-cpu`, 0.250 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=4, shape=`4x4`): `tenferro-trace` is 15.4x faster than the slowest successful cell (`pytorch-cpu`, 0.250 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=4, shape=`8x8`): `jax-cpu` is 17.5x faster than the slowest successful cell (`pytorch-cpu`, 0.258 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=4, shape=`8x8`): `tenferro-trace` is 14.9x faster than the slowest successful cell (`pytorch-cpu`, 0.258 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 19.7x faster than the slowest successful cell (`pytorch-cpu`, 0.150 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 25.9x faster than the slowest successful cell (`pytorch-cpu`, 0.238 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=4, shape=`4x4`): `tenferro-trace` is 10.1x faster than the slowest successful cell (`pytorch-cpu`, 0.238 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 20.2x faster than the slowest successful cell (`pytorch-cpu`, 0.152 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 15.7x faster than the slowest successful cell (`pytorch-cpu`, 0.146 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`2x2,rhs=1`): `jax-cpu` is 15.9x faster than the slowest successful cell (`pytorch-cpu`, 0.170 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`2x2,rhs=1`): `tenferro-trace` is 16.9x faster than the slowest successful cell (`pytorch-cpu`, 0.170 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`4x4,rhs=1`): `jax-cpu` is 23.8x faster than the slowest successful cell (`pytorch-cpu`, 0.175 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`4x4,rhs=1`): `tenferro-trace` is 17.0x faster than the slowest successful cell (`pytorch-cpu`, 0.175 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`8x8,rhs=1`): `jax-cpu` is 21.2x faster than the slowest successful cell (`pytorch-cpu`, 0.165 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`8x8,rhs=1`): `tenferro-trace` is 15.1x faster than the slowest successful cell (`pytorch-cpu`, 0.165 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/qr` (f64, threads=4, shape=`2x2`): `tenferro-eager` is 14.1x faster than the slowest successful cell (`pytorch-cpu`, 0.046 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/qr` (f64, threads=4, shape=`2x2`): `tenferro-trace` is 21.1x faster than the slowest successful cell (`pytorch-cpu`, 0.046 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/qr` (f64, threads=4, shape=`4x4`): `tenferro-eager` is 15.0x faster than the slowest successful cell (`pytorch-cpu`, 0.045 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/qr` (f64, threads=4, shape=`4x4`): `tenferro-trace` is 18.1x faster than the slowest successful cell (`pytorch-cpu`, 0.045 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/qr` (f64, threads=4, shape=`8x8`): `tenferro-eager` is 14.2x faster than the slowest successful cell (`pytorch-cpu`, 0.051 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/qr` (f64, threads=4, shape=`8x8`): `tenferro-trace` is 11.1x faster than the slowest successful cell (`pytorch-cpu`, 0.051 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

### Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

No cell exceeded the conservative physical bound by more than 10x.
