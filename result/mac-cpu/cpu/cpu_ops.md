# CPU Benchmark Results

- Target profile: `mac-cpu`
- tenferro-rs commit: `1ba9f33521691170c763dfce9b6c9bb56ca523c2`
- Benchmark commit: `e2e5dceeba8716fff613ceea5392ebd4fa73bd31`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/mac-cpu/cpu/einsum/20261129_172334/cpu_ops_report.md`.


- Suite: `cpu/cpu_ops`
- Target profile: `mac-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/mac-cpu/cpu/einsum/20261129_172334/run.yaml`
- Timestamp: `2026-11-29T17:23:34.813040+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one CPU ops run under `data/results/mac-cpu/cpu/einsum/20261129_172334`.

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

### CPU Benchmark Items

Small rows use time/memory-bounded batches, normalized per operation. Tenferro eager/trace share a CPU execution scope outside timing. Eager primal and backward rows reuse a borrowed session entered before sampling. A backward row times the forward pass plus `EagerTensor::backward` run through that session's engine, one operation per sample; its gradients are checked against scalar references before timing, and accumulated gradients are cleared after every sample, outside timing. Raw JSONL records contain batch durations and operation counts.

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| batched | `batched_eigh` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.007 ± 0.000 | 0.007 ± 0.000 | 0.008 ± 0.000 | 0.016 ± 0.002 | - | - |
| batched | `batched_eigh` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.021 ± 0.001 | 0.022 ± 0.011 | 0.019 ± 0.013 | 0.044 ± 0.012 | - | - |
| batched | `batched_eigh` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.023 ± 0.000 | 0.023 ± 0.005 | 0.024 ± 0.016 | 0.035 ± 0.001 | - | - |
| batched | `batched_eigh` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.086 ± 0.001 | 0.099 ± 0.014 | 0.082 ± 0.001 | 0.120 ± 0.026 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.008 ± 0.000 | 0.077 ± 0.011 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.008 ± 0.000 | 0.092 ± 0.011 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `4x4xbatch1024 (native batch layout)` | - | 0.037 ± 0.001 | 0.037 ± 0.001 | 0.036 ± 0.001 | 0.102 ± 0.005 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.009 ± 0.001 | 0.120 ± 0.040 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.005 ± 0.000 | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.095 ± 0.012 | - | - |
| batched | `batched_qr` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.005 ± 0.000 | 0.005 ± 0.000 | 0.009 ± 0.002 | 0.013 ± 0.001 | - | - |
| batched | `batched_qr` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.013 ± 0.002 | 0.013 ± 0.001 | 0.017 ± 0.000 | 0.029 ± 0.002 | - | - |
| batched | `batched_qr` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.009 ± 0.000 | 0.008 ± 0.000 | 0.012 ± 0.000 | 0.019 ± 0.001 | - | - |
| batched | `batched_qr` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.026 ± 0.000 | 0.029 ± 0.019 | 0.035 ± 0.000 | 0.048 ± 0.004 | - | - |
| batched | `batched_solve` | f64 | 1 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.005 ± 0.000 | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.009 ± 0.002 | - | - |
| batched | `batched_solve` | f64 | 1 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.010 ± 0.006 | 0.009 ± 0.001 | 0.015 ± 0.004 | 0.015 ± 0.007 | - | - |
| batched | `batched_solve` | f64 | 1 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.006 ± 0.000 | 0.006 ± 0.000 | 0.011 ± 0.000 | 0.011 ± 0.001 | - | - |
| batched | `batched_solve` | f64 | 1 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.013 ± 0.000 | 0.013 ± 0.004 | 0.019 ± 0.000 | 0.022 ± 0.004 | - | - |
| batched | `batched_svd` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.012 ± 0.000 | 0.011 ± 0.000 | 0.015 ± 0.002 | 0.043 ± 0.004 | - | - |
| batched | `batched_svd` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.036 ± 0.006 | 0.035 ± 0.001 | 0.041 ± 0.000 | 0.134 ± 0.019 | - | - |
| batched | `batched_svd` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.037 ± 0.001 | 0.036 ± 0.000 | 0.048 ± 0.003 | 0.090 ± 0.038 | - | - |
| batched | `batched_svd` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.140 ± 0.016 | 0.174 ± 0.069 | 0.164 ± 0.004 | 0.257 ± 0.028 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.035 ± 0.000 | 0.008 ± 0.000 | 0.055 ± 0.000 | 0.009 ± 0.003 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.038 ± 0.001 | 0.013 ± 0.004 | 0.058 ± 0.001 | 0.008 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.036 ± 0.001 | 0.009 ± 0.000 | 0.056 ± 0.001 | 0.015 ± 0.004 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.044 ± 0.001 | 0.022 ± 0.008 | 0.061 ± 0.006 | 0.031 ± 0.003 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.047 ± 0.001 | 0.026 ± 0.000 | 0.047 ± 0.011 | 0.017 ± 0.005 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.052 ± 0.001 | 0.045 ± 0.014 | 0.055 ± 0.006 | 0.019 ± 0.002 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.048 ± 0.001 | 0.030 ± 0.000 | 0.048 ± 0.001 | 0.015 ± 0.005 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.059 ± 0.002 | 0.066 ± 0.032 | 0.058 ± 0.002 | 0.030 ± 0.029 | - | - |
| large | `eigh` | f64 | 1 | `64x64` | - | 0.278 ± 0.052 | 0.260 ± 0.005 | 0.318 ± 0.020 | 0.565 ± 0.221 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `256x256` | - | 24.749 ± 3.619 | 11.177 ± 0.219 | 6.025 ± 1.115 | 6.533 ± 0.070 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `512x512` | - | 84.990 ± 2.202 | 61.930 ± 0.297 | 31.329 ± 0.509 | 43.209 ± 2.690 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `256x256` | - | 10.646 ± 4.722 | 11.084 ± 0.101 | 6.349 ± 1.118 | 6.463 ± 0.064 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `512x512` | - | 50.862 ± 1.043 | 61.843 ± 0.315 | 28.411 ± 10.861 | 41.547 ± 1.206 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 1 | `256x256` | - | 10.651 ± 0.722 | 5.257 ± 0.523 | 2.782 ± 0.686 | 2.756 ± 0.037 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 1 | `512x512` | - | 71.196 ± 1.609 | 35.376 ± 2.048 | 15.656 ± 0.306 | 18.749 ± 2.131 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 1 | `256x256` | - | 9.150 ± 0.154 | 4.996 ± 0.038 | 1.340 ± 0.170 | 2.569 ± 0.019 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 1 | `512x512` | - | 66.972 ± 1.929 | 42.030 ± 5.383 | 8.703 ± 0.064 | 17.630 ± 3.183 | - | - |
| large | `grad_sum_matmul` | f64 | 1 | `64x64` | - | 0.027 ± 0.025 | 0.019 ± 0.000 | 0.011 ± 0.020 | 0.033 ± 0.002 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 1 | `64x64` | - | 0.089 ± 0.002 | 0.053 ± 0.000 | 0.054 ± 0.009 | 0.070 ± 0.010 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 1 | `256x256` | - | 16.265 ± 1.418 | 8.021 ± 0.036 | 2.759 ± 0.096 | 4.683 ± 0.124 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 1 | `512x512` | - | 97.674 ± 5.384 | 54.668 ± 0.536 | 16.655 ± 1.097 | 42.930 ± 9.236 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 1 | `256x256` | - | 13.490 ± 1.574 | 7.970 ± 0.092 | 2.605 ± 0.041 | 4.425 ± 0.057 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 1 | `512x512` | - | 78.795 ± 2.024 | 55.233 ± 2.385 | 16.161 ± 0.775 | 40.674 ± 6.374 | - | - |
| large | `grad_sum_solve_backward` | f64 | 1 | `64x64,rhs=1` | - | 0.220 ± 0.014 | 0.079 ± 0.001 | 0.068 ± 0.010 | 0.053 ± 0.006 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 1 | `256x256,rhs=1` | - | 1.114 ± 0.028 | 1.006 ± 0.064 | 0.485 ± 0.064 | 0.307 ± 0.006 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 1 | `512x512,rhs=1` | - | 6.576 ± 0.081 | 6.327 ± 0.206 | 2.046 ± 0.095 | 1.666 ± 0.032 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 1 | `256x256,rhs=1` | - | 0.616 ± 0.043 | 1.030 ± 0.021 | 0.592 ± 0.053 | 0.320 ± 0.015 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 1 | `512x512,rhs=1` | - | 3.406 ± 0.024 | 6.220 ± 0.067 | 3.045 ± 0.048 | 1.766 ± 0.352 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 1 | `64x64` | - | 0.561 ± 0.558 | 0.714 ± 0.002 | 0.459 ± 0.023 | 0.487 ± 0.074 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `256x256` | - | 37.855 ± 3.032 | 20.189 ± 0.347 | 10.020 ± 0.748 | 10.785 ± 0.214 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `512x512` | - | 158.773 ± 2.080 | 121.256 ± 0.449 | 60.642 ± 12.168 | 66.197 ± 1.748 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `256x256` | - | 17.158 ± 3.892 | 19.745 ± 0.057 | 9.209 ± 0.058 | 10.885 ± 2.360 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `512x512` | - | 86.213 ± 0.916 | 123.605 ± 1.027 | 54.587 ± 4.910 | 84.442 ± 10.949 | - | - |
| large | `matmul` | f64 | 1 | `128x128` | - | 0.121 ± 0.077 | 0.106 ± 0.002 | 0.027 ± 0.006 | 0.133 ± 0.011 | - | - |
| large | `matmul` | f64 | 1 | `256x256` | - | 0.964 ± 1.101 | 0.804 ± 0.006 | 0.193 ± 0.013 | 0.891 ± 0.055 | - | - |
| large | `matmul_rect` | f64 | 1 | `256x1024 * 1024x256` | - | 3.333 ± 3.938 | 3.086 ± 0.030 | 0.650 ± 0.093 | 3.526 ± 0.173 | - | - |
| large | `qr` | f64 | 1 | `64x64` | - | 0.092 ± 0.021 | 0.094 ± 0.004 | 0.072 ± 0.004 | 0.095 ± 0.017 | - | - |
| large | `solve` | f64 | 1 | `64x64,rhs=1` | - | 0.021 ± 0.000 | 0.021 ± 0.002 | 0.032 ± 0.006 | 0.046 ± 0.014 | - | - |
| large | `solve` | f64 | 1 | `64x64,rhs=16` | - | 0.029 ± 0.001 | 0.026 ± 0.000 | 0.041 ± 0.007 | 0.069 ± 0.005 | - | - |
| large | `solve` | f64 | 1 | `64x64,rhs=64` | - | 0.086 ± 0.010 | 0.043 ± 0.005 | 0.074 ± 0.019 | 0.124 ± 0.006 | - | - |
| large | `svd` | f64 | 1 | `64x64` | - | 0.533 ± 0.069 | 0.480 ± 0.018 | 0.445 ± 0.026 | 0.444 ± 0.029 | - | - |
| small | `eigh` | f64 | 1 | `2x2` | - | 0.003 ± 0.000 | 0.004 ± 0.002 | 0.004 ± 0.000 | 0.008 ± 0.003 | - | - |
| small | `eigh` | f64 | 1 | `4x4` | - | 0.004 ± 0.001 | 0.005 ± 0.002 | 0.005 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `eigh` | f64 | 1 | `8x8` | - | 0.007 ± 0.001 | 0.007 ± 0.002 | 0.009 ± 0.002 | 0.012 ± 0.000 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 1 | `2x2` | - | 0.002 ± 0.000 | 0.005 ± 0.000 | 0.008 ± 0.000 | 0.070 ± 0.002 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 1 | `4x4` | - | 0.003 ± 0.001 | 0.006 ± 0.002 | 0.007 ± 0.000 | 0.073 ± 0.003 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 1 | `8x8` | - | 0.002 ± 0.000 | 0.005 ± 0.003 | 0.008 ± 0.000 | 0.091 ± 0.003 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `2x2` | - | 0.106 ± 0.002 | 0.021 ± 0.004 | 0.066 ± 0.002 | 0.010 ± 0.003 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `4x4` | - | 0.104 ± 0.004 | 0.019 ± 0.002 | 0.074 ± 0.015 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `8x8` | - | 0.110 ± 0.001 | 0.025 ± 0.002 | 0.097 ± 0.038 | 0.012 ± 0.001 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `2x2` | - | 0.033 ± 0.001 | 0.017 ± 0.004 | 0.058 ± 0.003 | 0.007 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `4x4` | - | 0.033 ± 0.000 | 0.019 ± 0.008 | 0.067 ± 0.005 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `8x8` | - | 0.037 ± 0.002 | 0.024 ± 0.000 | 0.110 ± 0.066 | 0.012 ± 0.002 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 1 | `2x2` | - | 0.377 ± 0.013 | 0.024 ± 0.003 | 0.107 ± 0.112 | 0.008 ± 0.002 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 1 | `4x4` | - | 0.377 ± 0.048 | 0.018 ± 0.000 | 0.105 ± 0.013 | 0.007 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 1 | `8x8` | - | 0.356 ± 0.023 | 0.020 ± 0.000 | 0.126 ± 0.063 | 0.010 ± 0.006 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 1 | `2x2` | - | 0.083 ± 0.053 | 0.018 ± 0.001 | 0.081 ± 0.005 | 0.007 ± 0.001 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 1 | `4x4` | - | 0.074 ± 0.002 | 0.018 ± 0.012 | 0.085 ± 0.013 | 0.009 ± 0.001 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 1 | `8x8` | - | 0.074 ± 0.004 | 0.018 ± 0.000 | 0.101 ± 0.023 | 0.007 ± 0.004 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 1 | `2x2` | - | 0.053 ± 0.172 | 0.008 ± 0.002 | 0.024 ± 0.001 | 0.007 ± 0.001 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 1 | `4x4` | - | 0.032 ± 0.001 | 0.007 ± 0.004 | 0.025 ± 0.004 | 0.008 ± 0.001 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 1 | `8x8` | - | 0.033 ± 0.005 | 0.007 ± 0.000 | 0.032 ± 0.003 | 0.011 ± 0.006 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 1 | `2x2` | - | 0.422 ± 0.034 | 0.031 ± 0.001 | 0.076 ± 0.005 | 0.008 ± 0.001 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 1 | `4x4` | - | 0.421 ± 0.053 | 0.031 ± 0.025 | 0.077 ± 0.008 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 1 | `8x8` | - | 0.417 ± 0.025 | 0.028 ± 0.001 | 0.098 ± 0.027 | 0.010 ± 0.001 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 1 | `2x2` | - | 0.067 ± 0.021 | 0.030 ± 0.014 | 0.075 ± 0.001 | 0.010 ± 0.004 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 1 | `4x4` | - | 0.068 ± 0.019 | 0.025 ± 0.006 | 0.092 ± 0.105 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 1 | `8x8` | - | 0.069 ± 0.002 | 0.027 ± 0.000 | 0.139 ± 0.120 | 0.011 ± 0.001 | - | - |
| small | `grad_sum_solve_backward` | f64 | 1 | `2x2,rhs=1` | - | 0.049 ± 0.004 | 0.026 ± 0.007 | 0.040 ± 0.005 | 0.010 ± 0.006 | - | - |
| small | `grad_sum_solve_backward` | f64 | 1 | `4x4,rhs=1` | - | 0.042 ± 0.001 | 0.020 ± 0.000 | 0.039 ± 0.001 | 0.009 ± 0.001 | - | - |
| small | `grad_sum_solve_backward` | f64 | 1 | `8x8,rhs=1` | - | 0.043 ± 0.001 | 0.021 ± 0.001 | 0.044 ± 0.007 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 1 | `2x2,rhs=1` | - | 0.072 ± 0.001 | 0.015 ± 0.004 | 0.175 ± 0.165 | 0.008 ± 0.005 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 1 | `4x4,rhs=1` | - | 0.070 ± 0.001 | 0.014 ± 0.000 | 0.158 ± 0.007 | 0.007 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 1 | `8x8,rhs=1` | - | 0.072 ± 0.000 | 0.015 ± 0.000 | 0.174 ± 0.015 | 0.011 ± 0.004 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 1 | `2x2,rhs=1` | - | 0.035 ± 0.001 | 0.016 ± 0.009 | 0.076 ± 0.001 | 0.007 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 1 | `4x4,rhs=1` | - | 0.035 ± 0.001 | 0.014 ± 0.002 | 0.074 ± 0.001 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 1 | `8x8,rhs=1` | - | 0.051 ± 0.029 | 0.015 ± 0.000 | 0.084 ± 0.008 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 1 | `2x2` | - | 0.043 ± 0.010 | 0.017 ± 0.006 | 0.032 ± 0.005 | 0.012 ± 0.006 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 1 | `4x4` | - | 0.038 ± 0.001 | 0.016 ± 0.008 | 0.033 ± 0.002 | 0.012 ± 0.001 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 1 | `8x8` | - | 0.048 ± 0.006 | 0.022 ± 0.000 | 0.058 ± 0.021 | 0.026 ± 0.020 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `2x2` | - | 0.092 ± 0.007 | 0.014 ± 0.010 | 0.090 ± 0.007 | 0.013 ± 0.008 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `4x4` | - | 0.088 ± 0.001 | 0.014 ± 0.000 | 0.093 ± 0.115 | 0.011 ± 0.001 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `8x8` | - | 0.100 ± 0.002 | 0.024 ± 0.001 | 0.125 ± 0.013 | 0.018 ± 0.002 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `2x2` | - | 0.031 ± 0.001 | 0.011 ± 0.000 | 0.061 ± 0.006 | 0.012 ± 0.009 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `4x4` | - | 0.032 ± 0.001 | 0.014 ± 0.009 | 0.065 ± 0.002 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `8x8` | - | 0.039 ± 0.001 | 0.023 ± 0.015 | 0.088 ± 0.051 | 0.018 ± 0.001 | - | - |
| small | `matmul` | f64 | 1 | `2x2` | - | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.001 ± 0.000 | 0.005 ± 0.000 | - | - |
| small | `matmul` | f64 | 1 | `32x32` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.002 ± 0.000 | 0.011 ± 0.008 | - | - |
| small | `matmul` | f64 | 1 | `4x4` | - | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.001 ± 0.000 | 0.005 ± 0.000 | - | - |
| small | `matmul` | f64 | 1 | `64x64` | - | 0.020 ± 0.001 | 0.017 ± 0.000 | 0.007 ± 0.000 | 0.022 ± 0.001 | - | - |
| small | `matmul` | f64 | 1 | `8x8` | - | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.001 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `qr` | f64 | 1 | `2x2` | - | 0.003 ± 0.000 | 0.003 ± 0.002 | 0.003 ± 0.000 | 0.009 ± 0.004 | - | - |
| small | `qr` | f64 | 1 | `4x4` | - | 0.004 ± 0.003 | 0.003 ± 0.002 | 0.003 ± 0.003 | 0.008 ± 0.001 | - | - |
| small | `qr` | f64 | 1 | `8x8` | - | 0.004 ± 0.000 | 0.003 ± 0.002 | 0.004 ± 0.000 | 0.009 ± 0.001 | - | - |
| small | `solve` | f64 | 1 | `2x2,rhs=1` | - | 0.004 ± 0.000 | 0.005 ± 0.004 | 0.008 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `2x2,rhs=4` | - | 0.004 ± 0.000 | 0.007 ± 0.001 | 0.008 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `4x4,rhs=1` | - | 0.003 ± 0.000 | 0.005 ± 0.001 | 0.008 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `4x4,rhs=4` | - | 0.003 ± 0.000 | 0.005 ± 0.004 | 0.010 ± 0.003 | 0.006 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `8x8,rhs=1` | - | 0.004 ± 0.003 | 0.004 ± 0.002 | 0.014 ± 0.003 | 0.007 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `8x8,rhs=4` | - | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.010 ± 0.002 | 0.007 ± 0.001 | - | - |
| small | `svd` | f64 | 1 | `2x2` | - | 0.004 ± 0.000 | 0.007 ± 0.004 | 0.006 ± 0.000 | 0.011 ± 0.003 | - | - |
| small | `svd` | f64 | 1 | `4x4` | - | 0.005 ± 0.003 | 0.006 ± 0.004 | 0.008 ± 0.000 | 0.014 ± 0.001 | - | - |
| small | `svd` | f64 | 1 | `8x8` | - | 0.010 ± 0.000 | 0.010 ± 0.005 | 0.015 ± 0.001 | 0.020 ± 0.000 | - | - |

### Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch16 (native batch layout)`): `pytorch-cpu` is 10.1x faster than the slowest successful cell (`jax-cpu`, 0.077 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch16 (native batch layout)`): `tenferro-eager` is 32.1x faster than the slowest successful cell (`jax-cpu`, 0.077 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch16 (native batch layout)`): `tenferro-trace` is 30.9x faster than the slowest successful cell (`jax-cpu`, 0.077 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch64 (native batch layout)`): `pytorch-cpu` is 11.6x faster than the slowest successful cell (`jax-cpu`, 0.092 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch64 (native batch layout)`): `tenferro-eager` is 27.0x faster than the slowest successful cell (`jax-cpu`, 0.092 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch64 (native batch layout)`): `tenferro-trace` is 27.2x faster than the slowest successful cell (`jax-cpu`, 0.092 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch16 (native batch layout)`): `pytorch-cpu` is 14.0x faster than the slowest successful cell (`jax-cpu`, 0.120 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch16 (native batch layout)`): `tenferro-eager` is 41.4x faster than the slowest successful cell (`jax-cpu`, 0.120 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch16 (native batch layout)`): `tenferro-trace` is 43.9x faster than the slowest successful cell (`jax-cpu`, 0.120 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch64 (native batch layout)`): `tenferro-eager` is 20.0x faster than the slowest successful cell (`jax-cpu`, 0.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch64 (native batch layout)`): `tenferro-trace` is 20.2x faster than the slowest successful cell (`jax-cpu`, 0.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`2x2`): `tenferro-eager` is 28.2x faster than the slowest successful cell (`jax-cpu`, 0.070 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`2x2`): `tenferro-trace` is 15.5x faster than the slowest successful cell (`jax-cpu`, 0.070 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`4x4`): `tenferro-eager` is 28.5x faster than the slowest successful cell (`jax-cpu`, 0.073 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`4x4`): `tenferro-trace` is 12.8x faster than the slowest successful cell (`jax-cpu`, 0.073 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`8x8`): `pytorch-cpu` is 10.9x faster than the slowest successful cell (`jax-cpu`, 0.091 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`8x8`): `tenferro-eager` is 40.5x faster than the slowest successful cell (`jax-cpu`, 0.091 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`8x8`): `tenferro-trace` is 20.1x faster than the slowest successful cell (`jax-cpu`, 0.091 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_eigh_jvp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 10.4x faster than the slowest successful cell (`tenferro-eager`, 0.106 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_eigh_jvp` (f64, threads=1, shape=`4x4`): `jax-cpu` is 12.4x faster than the slowest successful cell (`tenferro-eager`, 0.104 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 46.2x faster than the slowest successful cell (`tenferro-eager`, 0.377 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=1, shape=`2x2`): `tenferro-trace` is 16.0x faster than the slowest successful cell (`tenferro-eager`, 0.377 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=1, shape=`4x4`): `jax-cpu` is 53.1x faster than the slowest successful cell (`tenferro-eager`, 0.377 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=1, shape=`4x4`): `tenferro-trace` is 20.5x faster than the slowest successful cell (`tenferro-eager`, 0.377 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=1, shape=`8x8`): `jax-cpu` is 36.0x faster than the slowest successful cell (`tenferro-eager`, 0.356 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=1, shape=`8x8`): `tenferro-trace` is 18.2x faster than the slowest successful cell (`tenferro-eager`, 0.356 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 11.4x faster than the slowest successful cell (`tenferro-eager`, 0.083 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=1, shape=`8x8`): `jax-cpu` is 13.8x faster than the slowest successful cell (`pytorch-cpu`, 0.101 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 55.4x faster than the slowest successful cell (`tenferro-eager`, 0.422 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=1, shape=`2x2`): `tenferro-trace` is 13.8x faster than the slowest successful cell (`tenferro-eager`, 0.422 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=1, shape=`4x4`): `jax-cpu` is 50.3x faster than the slowest successful cell (`tenferro-eager`, 0.421 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=1, shape=`4x4`): `tenferro-trace` is 13.4x faster than the slowest successful cell (`tenferro-eager`, 0.421 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=1, shape=`8x8`): `jax-cpu` is 42.6x faster than the slowest successful cell (`tenferro-eager`, 0.417 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=1, shape=`8x8`): `tenferro-trace` is 14.9x faster than the slowest successful cell (`tenferro-eager`, 0.417 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=1, shape=`4x4`): `jax-cpu` is 10.1x faster than the slowest successful cell (`pytorch-cpu`, 0.092 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=1, shape=`8x8`): `jax-cpu` is 13.1x faster than the slowest successful cell (`pytorch-cpu`, 0.139 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`2x2,rhs=1`): `jax-cpu` is 23.2x faster than the slowest successful cell (`pytorch-cpu`, 0.175 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`2x2,rhs=1`): `tenferro-trace` is 12.0x faster than the slowest successful cell (`pytorch-cpu`, 0.175 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`4x4,rhs=1`): `jax-cpu` is 21.7x faster than the slowest successful cell (`pytorch-cpu`, 0.158 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`4x4,rhs=1`): `tenferro-trace` is 11.2x faster than the slowest successful cell (`pytorch-cpu`, 0.158 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`8x8,rhs=1`): `jax-cpu` is 16.0x faster than the slowest successful cell (`pytorch-cpu`, 0.174 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`8x8,rhs=1`): `tenferro-trace` is 11.6x faster than the slowest successful cell (`pytorch-cpu`, 0.174 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_vjp` (f64, threads=1, shape=`2x2,rhs=1`): `jax-cpu` is 10.2x faster than the slowest successful cell (`pytorch-cpu`, 0.076 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

### Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

No cell exceeded the conservative physical bound by more than 10x.

## Threads: 4

Source report: `data/results/mac-cpu/cpu/einsum/20261129_180039/cpu_ops_report.md`.


- Suite: `cpu/cpu_ops`
- Target profile: `mac-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/mac-cpu/cpu/einsum/20261129_180039/run.yaml`
- Timestamp: `2026-11-29T18:00:39.099847+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one CPU ops run under `data/results/mac-cpu/cpu/einsum/20261129_180039`.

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

### CPU Benchmark Items

Small rows use time/memory-bounded batches, normalized per operation. Tenferro eager/trace share a CPU execution scope outside timing. Eager primal and backward rows reuse a borrowed session entered before sampling. A backward row times the forward pass plus `EagerTensor::backward` run through that session's engine, one operation per sample; its gradients are checked against scalar references before timing, and accumulated gradients are cleared after every sample, outside timing. Raw JSONL records contain batch durations and operation counts.

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| batched | `batched_eigh` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.008 ± 0.000 | 0.009 ± 0.006 | 0.008 ± 0.001 | 0.017 ± 0.004 | - | - |
| batched | `batched_eigh` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.023 ± 0.001 | 0.022 ± 0.002 | 0.020 ± 0.001 | 0.067 ± 0.007 | - | - |
| batched | `batched_eigh` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.024 ± 0.001 | 0.024 ± 0.000 | 0.027 ± 0.001 | 0.039 ± 0.019 | - | - |
| batched | `batched_eigh` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.094 ± 0.005 | 0.090 ± 0.001 | 0.110 ± 0.020 | 0.122 ± 0.006 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.008 ± 0.008 | 0.090 ± 0.047 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.008 ± 0.002 | 0.089 ± 0.008 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `4x4xbatch1024 (native batch layout)` | - | 0.039 ± 0.001 | 0.042 ± 0.000 | 0.095 ± 0.008 | 0.235 ± 0.014 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.009 ± 0.001 | 0.112 ± 0.064 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.005 ± 0.000 | 0.005 ± 0.001 | 0.010 ± 0.001 | 0.079 ± 0.026 | - | - |
| batched | `batched_qr` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.006 ± 0.000 | 0.005 ± 0.000 | 0.056 ± 0.002 | 0.013 ± 0.001 | - | - |
| batched | `batched_qr` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.014 ± 0.000 | 0.013 ± 0.001 | 0.067 ± 0.034 | 0.027 ± 0.001 | - | - |
| batched | `batched_qr` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.009 ± 0.000 | 0.009 ± 0.002 | 0.063 ± 0.017 | 0.030 ± 0.020 | - | - |
| batched | `batched_qr` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.029 ± 0.002 | 0.027 ± 0.001 | 0.094 ± 0.034 | 0.076 ± 0.010 | - | - |
| batched | `batched_solve` | f64 | 4 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.005 ± 0.000 | 0.006 ± 0.000 | 0.046 ± 0.013 | 0.010 ± 0.007 | - | - |
| batched | `batched_solve` | f64 | 4 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.011 ± 0.000 | 0.010 ± 0.001 | 0.046 ± 0.033 | 0.035 ± 0.007 | - | - |
| batched | `batched_solve` | f64 | 4 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.012 ± 0.001 | 0.007 ± 0.000 | 0.054 ± 0.028 | 0.011 ± 0.002 | - | - |
| batched | `batched_solve` | f64 | 4 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.014 ± 0.001 | 0.013 ± 0.000 | 0.093 ± 0.020 | 0.050 ± 0.026 | - | - |
| batched | `batched_svd` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.012 ± 0.001 | 0.012 ± 0.001 | 0.015 ± 0.002 | 0.041 ± 0.003 | - | - |
| batched | `batched_svd` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.042 ± 0.001 | 0.037 ± 0.000 | 0.058 ± 0.050 | 0.131 ± 0.002 | - | - |
| batched | `batched_svd` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.038 ± 0.000 | 0.040 ± 0.002 | 0.065 ± 0.025 | 0.096 ± 0.023 | - | - |
| batched | `batched_svd` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.152 ± 0.004 | 0.143 ± 0.001 | 0.222 ± 0.192 | 0.273 ± 0.013 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.080 ± 0.028 | 0.009 ± 0.004 | 0.058 ± 0.044 | 0.008 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.040 ± 0.003 | 0.013 ± 0.000 | 0.057 ± 0.002 | 0.009 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.037 ± 0.001 | 0.010 ± 0.000 | 0.060 ± 0.004 | 0.025 ± 0.005 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.047 ± 0.002 | 0.017 ± 0.000 | 0.091 ± 0.068 | 0.083 ± 0.044 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.049 ± 0.002 | 0.032 ± 0.006 | 0.174 ± 0.123 | 0.015 ± 0.002 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.056 ± 0.005 | 0.044 ± 0.001 | 0.140 ± 0.031 | 0.046 ± 0.002 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.050 ± 0.001 | 0.033 ± 0.000 | 0.125 ± 0.039 | 0.028 ± 0.002 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.066 ± 0.005 | 0.060 ± 0.000 | 0.208 ± 0.034 | 0.061 ± 0.002 | - | - |
| large | `eigh` | f64 | 4 | `64x64` | - | 0.306 ± 0.007 | 0.276 ± 0.004 | 0.404 ± 0.097 | 0.371 ± 0.157 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `256x256` | - | 16.171 ± 0.495 | 11.756 ± 0.267 | 5.895 ± 0.218 | 6.475 ± 0.185 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `512x512` | - | 99.329 ± 31.906 | 62.634 ± 4.599 | 38.322 ± 5.235 | 46.825 ± 3.260 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `256x256` | - | 9.588 ± 1.345 | 11.698 ± 0.203 | 5.323 ± 0.080 | 6.871 ± 1.222 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `512x512` | - | 59.607 ± 11.082 | 62.957 ± 0.607 | 37.082 ± 4.572 | 43.833 ± 3.015 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 4 | `256x256` | - | 9.696 ± 0.544 | 5.810 ± 0.187 | 7.844 ± 2.019 | 2.909 ± 0.621 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 4 | `512x512` | - | 64.537 ± 15.508 | 31.283 ± 0.449 | 17.431 ± 0.536 | 20.415 ± 4.134 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 4 | `256x256` | - | 9.872 ± 1.067 | 5.887 ± 0.331 | 3.552 ± 2.292 | 2.349 ± 0.288 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 4 | `512x512` | - | 68.983 ± 9.094 | 32.813 ± 2.927 | 10.829 ± 0.721 | 24.136 ± 6.267 | - | - |
| large | `grad_sum_matmul` | f64 | 4 | `64x64` | - | 0.058 ± 0.016 | 0.045 ± 0.022 | 0.012 ± 0.001 | 0.039 ± 0.004 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 4 | `64x64` | - | 0.283 ± 0.095 | 0.082 ± 0.007 | 0.048 ± 0.004 | 0.094 ± 0.009 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 4 | `256x256` | - | 13.814 ± 0.455 | 8.198 ± 0.141 | 3.372 ± 0.401 | 4.873 ± 0.680 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 4 | `512x512` | - | 74.780 ± 7.249 | 74.961 ± 12.564 | 26.607 ± 4.980 | 23.180 ± 1.043 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 4 | `256x256` | - | 10.607 ± 1.630 | 8.216 ± 0.216 | 3.188 ± 1.210 | 4.078 ± 0.111 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 4 | `512x512` | - | 62.043 ± 1.961 | 57.045 ± 5.204 | 23.663 ± 2.622 | 23.438 ± 5.777 | - | - |
| large | `grad_sum_solve_backward` | f64 | 4 | `64x64,rhs=1` | - | 0.077 ± 0.038 | 0.086 ± 0.002 | 0.077 ± 0.009 | 0.068 ± 0.008 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 4 | `256x256,rhs=1` | - | 1.916 ± 0.067 | 1.952 ± 0.497 | 1.330 ± 0.026 | 0.457 ± 0.163 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 4 | `512x512,rhs=1` | - | 8.705 ± 0.144 | 9.373 ± 0.274 | 2.579 ± 0.254 | 2.091 ± 2.463 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 4 | `256x256,rhs=1` | - | 0.999 ± 0.021 | 1.897 ± 0.055 | 1.639 ± 0.313 | 0.834 ± 0.427 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 4 | `512x512,rhs=1` | - | 4.682 ± 0.376 | 9.393 ± 0.251 | 3.781 ± 0.182 | 1.798 ± 0.114 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 4 | `64x64` | - | 0.782 ± 0.093 | 0.865 ± 0.012 | 0.523 ± 0.057 | 0.520 ± 0.326 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `256x256` | - | 28.454 ± 1.840 | 20.433 ± 0.145 | 11.013 ± 0.127 | 12.866 ± 4.737 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `512x512` | - | 174.407 ± 13.339 | 129.470 ± 11.748 | 61.994 ± 2.572 | 65.035 ± 2.743 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `256x256` | - | 15.339 ± 0.373 | 20.523 ± 0.461 | 9.383 ± 0.322 | 11.003 ± 0.359 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `512x512` | - | 87.016 ± 12.911 | 136.388 ± 31.279 | 55.959 ± 5.514 | 64.088 ± 3.507 | - | - |
| large | `matmul` | f64 | 4 | `128x128` | - | 0.155 ± 0.004 | 0.155 ± 0.008 | 0.026 ± 0.005 | 0.186 ± 0.038 | - | - |
| large | `matmul` | f64 | 4 | `256x256` | - | 0.666 ± 0.014 | 0.662 ± 0.012 | 0.181 ± 0.032 | 0.693 ± 0.037 | - | - |
| large | `matmul_rect` | f64 | 4 | `256x1024 * 1024x256` | - | 2.537 ± 0.209 | 2.303 ± 0.405 | 0.749 ± 0.097 | 2.447 ± 0.976 | - | - |
| large | `qr` | f64 | 4 | `64x64` | - | 0.110 ± 0.006 | 0.096 ± 0.004 | 0.138 ± 0.047 | 0.095 ± 0.008 | - | - |
| large | `solve` | f64 | 4 | `64x64,rhs=1` | - | 0.024 ± 0.001 | 0.022 ± 0.001 | 0.033 ± 0.003 | 0.071 ± 0.020 | - | - |
| large | `solve` | f64 | 4 | `64x64,rhs=16` | - | 0.033 ± 0.002 | 0.027 ± 0.001 | 0.049 ± 0.021 | 0.097 ± 0.027 | - | - |
| large | `solve` | f64 | 4 | `64x64,rhs=64` | - | 0.067 ± 0.004 | 0.048 ± 0.008 | 0.119 ± 0.064 | 0.177 ± 0.040 | - | - |
| large | `svd` | f64 | 4 | `64x64` | - | 0.515 ± 0.033 | 0.480 ± 0.002 | 0.636 ± 0.188 | 0.454 ± 0.013 | - | - |
| small | `eigh` | f64 | 4 | `2x2` | - | 0.004 ± 0.003 | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `eigh` | f64 | 4 | `4x4` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.007 ± 0.009 | 0.011 ± 0.003 | - | - |
| small | `eigh` | f64 | 4 | `8x8` | - | 0.009 ± 0.001 | 0.007 ± 0.000 | 0.010 ± 0.000 | 0.013 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 4 | `2x2` | - | 0.004 ± 0.002 | 0.005 ± 0.000 | 0.008 ± 0.000 | 0.075 ± 0.013 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 4 | `4x4` | - | 0.004 ± 0.002 | 0.005 ± 0.000 | 0.008 ± 0.000 | 0.082 ± 0.005 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 4 | `8x8` | - | 0.002 ± 0.000 | 0.005 ± 0.000 | 0.009 ± 0.001 | 0.108 ± 0.036 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `2x2` | - | 0.163 ± 0.079 | 0.017 ± 0.001 | 0.075 ± 0.005 | 0.009 ± 0.005 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `4x4` | - | 0.133 ± 0.015 | 0.020 ± 0.000 | 0.094 ± 0.019 | 0.012 ± 0.005 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `8x8` | - | 0.134 ± 0.014 | 0.026 ± 0.002 | 0.086 ± 0.010 | 0.026 ± 0.003 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `2x2` | - | 0.047 ± 0.016 | 0.017 ± 0.001 | 0.063 ± 0.005 | 0.012 ± 0.005 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `4x4` | - | 0.038 ± 0.004 | 0.020 ± 0.001 | 0.135 ± 0.089 | 0.010 ± 0.001 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `8x8` | - | 0.044 ± 0.002 | 0.026 ± 0.000 | 0.075 ± 0.003 | 0.023 ± 0.006 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 4 | `2x2` | - | 0.550 ± 0.088 | 0.021 ± 0.001 | 0.400 ± 0.026 | 0.011 ± 0.005 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 4 | `4x4` | - | 0.389 ± 0.040 | 0.021 ± 0.001 | 0.556 ± 0.158 | 0.015 ± 0.009 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 4 | `8x8` | - | 0.418 ± 0.034 | 0.022 ± 0.000 | 0.398 ± 0.072 | 0.019 ± 0.011 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 4 | `2x2` | - | 0.099 ± 0.057 | 0.019 ± 0.001 | 0.257 ± 0.071 | 0.024 ± 0.014 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 4 | `4x4` | - | 0.086 ± 0.010 | 0.019 ± 0.000 | 0.432 ± 0.130 | 0.009 ± 0.001 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 4 | `8x8` | - | 0.089 ± 0.006 | 0.020 ± 0.000 | 0.302 ± 0.029 | 0.018 ± 0.001 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 4 | `2x2` | - | 0.051 ± 0.018 | 0.007 ± 0.000 | 0.024 ± 0.003 | 0.007 ± 0.001 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 4 | `4x4` | - | 0.036 ± 0.005 | 0.007 ± 0.000 | 0.029 ± 0.011 | 0.009 ± 0.001 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 4 | `8x8` | - | 0.040 ± 0.004 | 0.007 ± 0.000 | 0.033 ± 0.002 | 0.013 ± 0.009 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 4 | `2x2` | - | 0.475 ± 0.439 | 0.029 ± 0.001 | 0.198 ± 0.025 | 0.010 ± 0.002 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 4 | `4x4` | - | 0.427 ± 0.016 | 0.030 ± 0.001 | 0.209 ± 0.228 | 0.014 ± 0.006 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 4 | `8x8` | - | 0.472 ± 0.033 | 0.030 ± 0.000 | 0.247 ± 0.116 | 0.016 ± 0.001 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 4 | `2x2` | - | 0.099 ± 0.060 | 0.027 ± 0.000 | 0.200 ± 0.012 | 0.019 ± 0.019 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 4 | `4x4` | - | 0.082 ± 0.017 | 0.028 ± 0.000 | 0.191 ± 0.141 | 0.009 ± 0.001 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 4 | `8x8` | - | 0.084 ± 0.008 | 0.030 ± 0.000 | 0.234 ± 0.123 | 0.015 ± 0.002 | - | - |
| small | `grad_sum_solve_backward` | f64 | 4 | `2x2,rhs=1` | - | 0.161 ± 0.008 | 0.022 ± 0.000 | 0.040 ± 0.002 | 0.012 ± 0.005 | - | - |
| small | `grad_sum_solve_backward` | f64 | 4 | `4x4,rhs=1` | - | 0.056 ± 0.003 | 0.023 ± 0.002 | 0.046 ± 0.042 | 0.010 ± 0.002 | - | - |
| small | `grad_sum_solve_backward` | f64 | 4 | `8x8,rhs=1` | - | 0.047 ± 0.020 | 0.024 ± 0.001 | 0.056 ± 0.026 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 4 | `2x2,rhs=1` | - | 0.094 ± 0.024 | 0.016 ± 0.000 | 0.191 ± 0.041 | 0.011 ± 0.008 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 4 | `4x4,rhs=1` | - | 0.073 ± 0.001 | 0.016 ± 0.000 | 0.206 ± 0.064 | 0.009 ± 0.005 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 4 | `8x8,rhs=1` | - | 0.073 ± 0.004 | 0.016 ± 0.000 | 0.201 ± 0.045 | 0.008 ± 0.001 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 4 | `2x2,rhs=1` | - | 0.050 ± 0.002 | 0.016 ± 0.001 | 0.115 ± 0.071 | 0.012 ± 0.004 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 4 | `4x4,rhs=1` | - | 0.039 ± 0.001 | 0.016 ± 0.001 | 0.131 ± 0.086 | 0.008 ± 0.001 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 4 | `8x8,rhs=1` | - | 0.039 ± 0.002 | 0.017 ± 0.002 | 0.087 ± 0.006 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 4 | `2x2` | - | 0.114 ± 0.008 | 0.012 ± 0.000 | 0.033 ± 0.002 | 0.012 ± 0.003 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 4 | `4x4` | - | 0.049 ± 0.002 | 0.015 ± 0.000 | 0.052 ± 0.038 | 0.014 ± 0.001 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 4 | `8x8` | - | 0.052 ± 0.028 | 0.023 ± 0.001 | 0.049 ± 0.038 | 0.045 ± 0.014 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `2x2` | - | 0.116 ± 0.071 | 0.013 ± 0.001 | 0.099 ± 0.057 | 0.012 ± 0.001 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `4x4` | - | 0.115 ± 0.016 | 0.016 ± 0.000 | 0.112 ± 0.072 | 0.015 ± 0.014 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `8x8` | - | 0.121 ± 0.018 | 0.024 ± 0.001 | 0.130 ± 0.027 | 0.045 ± 0.006 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `2x2` | - | 0.047 ± 0.006 | 0.012 ± 0.000 | 0.064 ± 0.008 | 0.013 ± 0.005 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `4x4` | - | 0.039 ± 0.001 | 0.015 ± 0.001 | 0.095 ± 0.023 | 0.014 ± 0.002 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `8x8` | - | 0.046 ± 0.001 | 0.023 ± 0.001 | 0.093 ± 0.026 | 0.046 ± 0.002 | - | - |
| small | `matmul` | f64 | 4 | `2x2` | - | 0.003 ± 0.001 | 0.002 ± 0.000 | 0.001 ± 0.000 | 0.006 ± 0.002 | - | - |
| small | `matmul` | f64 | 4 | `32x32` | - | 0.008 ± 0.002 | 0.005 ± 0.000 | 0.002 ± 0.000 | 0.012 ± 0.003 | - | - |
| small | `matmul` | f64 | 4 | `4x4` | - | 0.003 ± 0.002 | 0.002 ± 0.000 | 0.001 ± 0.000 | 0.009 ± 0.005 | - | - |
| small | `matmul` | f64 | 4 | `64x64` | - | 0.023 ± 0.015 | 0.021 ± 0.007 | 0.007 ± 0.001 | 0.061 ± 0.007 | - | - |
| small | `matmul` | f64 | 4 | `8x8` | - | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.001 ± 0.000 | 0.007 ± 0.001 | - | - |
| small | `qr` | f64 | 4 | `2x2` | - | 0.009 ± 0.005 | 0.003 ± 0.000 | 0.047 ± 0.003 | 0.008 ± 0.001 | - | - |
| small | `qr` | f64 | 4 | `4x4` | - | 0.004 ± 0.000 | 0.003 ± 0.000 | 0.052 ± 0.014 | 0.009 ± 0.001 | - | - |
| small | `qr` | f64 | 4 | `8x8` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.048 ± 0.026 | 0.009 ± 0.001 | - | - |
| small | `solve` | f64 | 4 | `2x2,rhs=1` | - | 0.005 ± 0.002 | 0.004 ± 0.000 | 0.009 ± 0.001 | 0.006 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `2x2,rhs=4` | - | 0.005 ± 0.002 | 0.004 ± 0.001 | 0.009 ± 0.000 | 0.006 ± 0.002 | - | - |
| small | `solve` | f64 | 4 | `4x4,rhs=1` | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.019 ± 0.013 | 0.007 ± 0.003 | - | - |
| small | `solve` | f64 | 4 | `4x4,rhs=4` | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.013 ± 0.010 | 0.007 ± 0.005 | - | - |
| small | `solve` | f64 | 4 | `8x8,rhs=1` | - | 0.004 ± 0.001 | 0.005 ± 0.000 | 0.010 ± 0.001 | 0.007 ± 0.001 | - | - |
| small | `solve` | f64 | 4 | `8x8,rhs=4` | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.010 ± 0.001 | 0.007 ± 0.003 | - | - |
| small | `svd` | f64 | 4 | `2x2` | - | 0.007 ± 0.004 | 0.003 ± 0.000 | 0.006 ± 0.001 | 0.012 ± 0.007 | - | - |
| small | `svd` | f64 | 4 | `4x4` | - | 0.008 ± 0.002 | 0.005 ± 0.000 | 0.009 ± 0.006 | 0.016 ± 0.006 | - | - |
| small | `svd` | f64 | 4 | `8x8` | - | 0.012 ± 0.001 | 0.010 ± 0.001 | 0.018 ± 0.001 | 0.022 ± 0.001 | - | - |

### Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch16 (native batch layout)`): `pytorch-cpu` is 11.0x faster than the slowest successful cell (`jax-cpu`, 0.090 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch16 (native batch layout)`): `tenferro-eager` is 35.4x faster than the slowest successful cell (`jax-cpu`, 0.090 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch16 (native batch layout)`): `tenferro-trace` is 32.1x faster than the slowest successful cell (`jax-cpu`, 0.090 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch64 (native batch layout)`): `pytorch-cpu` is 10.7x faster than the slowest successful cell (`jax-cpu`, 0.089 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch64 (native batch layout)`): `tenferro-eager` is 24.8x faster than the slowest successful cell (`jax-cpu`, 0.089 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch64 (native batch layout)`): `tenferro-trace` is 24.8x faster than the slowest successful cell (`jax-cpu`, 0.089 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch16 (native batch layout)`): `pytorch-cpu` is 12.9x faster than the slowest successful cell (`jax-cpu`, 0.112 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch16 (native batch layout)`): `tenferro-eager` is 37.4x faster than the slowest successful cell (`jax-cpu`, 0.112 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch16 (native batch layout)`): `tenferro-trace` is 36.9x faster than the slowest successful cell (`jax-cpu`, 0.112 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch64 (native batch layout)`): `tenferro-eager` is 15.9x faster than the slowest successful cell (`jax-cpu`, 0.079 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch64 (native batch layout)`): `tenferro-trace` is 16.6x faster than the slowest successful cell (`jax-cpu`, 0.079 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_qr` (f64, threads=4, shape=`2x2xbatch16 (native batch layout)`): `tenferro-trace` is 10.6x faster than the slowest successful cell (`pytorch-cpu`, 0.056 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=4, shape=`2x2xbatch16 (native batch layout)`): `jax-cpu` is 10.5x faster than the slowest successful cell (`tenferro-eager`, 0.080 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_solve_backward` (f64, threads=4, shape=`2x2xbatch16 (native batch layout),rhs=1`): `jax-cpu` is 11.9x faster than the slowest successful cell (`pytorch-cpu`, 0.174 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`2x2`): `tenferro-eager` is 19.7x faster than the slowest successful cell (`jax-cpu`, 0.075 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`2x2`): `tenferro-trace` is 15.7x faster than the slowest successful cell (`jax-cpu`, 0.075 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`4x4`): `pytorch-cpu` is 10.6x faster than the slowest successful cell (`jax-cpu`, 0.082 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`4x4`): `tenferro-eager` is 20.4x faster than the slowest successful cell (`jax-cpu`, 0.082 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`4x4`): `tenferro-trace` is 16.9x faster than the slowest successful cell (`jax-cpu`, 0.082 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`8x8`): `pytorch-cpu` is 11.7x faster than the slowest successful cell (`jax-cpu`, 0.108 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`8x8`): `tenferro-eager` is 43.4x faster than the slowest successful cell (`jax-cpu`, 0.108 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`8x8`): `tenferro-trace` is 21.9x faster than the slowest successful cell (`jax-cpu`, 0.108 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_eigh_jvp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 18.0x faster than the slowest successful cell (`tenferro-eager`, 0.163 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_eigh_jvp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 11.1x faster than the slowest successful cell (`tenferro-eager`, 0.133 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_eigh_vjp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 13.1x faster than the slowest successful cell (`pytorch-cpu`, 0.135 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 52.0x faster than the slowest successful cell (`tenferro-eager`, 0.550 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`2x2`): `tenferro-trace` is 26.8x faster than the slowest successful cell (`tenferro-eager`, 0.550 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 37.3x faster than the slowest successful cell (`pytorch-cpu`, 0.556 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`4x4`): `tenferro-trace` is 26.8x faster than the slowest successful cell (`pytorch-cpu`, 0.556 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`8x8`): `jax-cpu` is 22.4x faster than the slowest successful cell (`tenferro-eager`, 0.418 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`8x8`): `tenferro-trace` is 19.3x faster than the slowest successful cell (`tenferro-eager`, 0.418 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 10.9x faster than the slowest successful cell (`pytorch-cpu`, 0.257 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=4, shape=`2x2`): `tenferro-trace` is 13.4x faster than the slowest successful cell (`pytorch-cpu`, 0.257 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 47.1x faster than the slowest successful cell (`pytorch-cpu`, 0.432 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=4, shape=`4x4`): `tenferro-trace` is 22.6x faster than the slowest successful cell (`pytorch-cpu`, 0.432 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=4, shape=`8x8`): `jax-cpu` is 16.7x faster than the slowest successful cell (`pytorch-cpu`, 0.302 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=4, shape=`8x8`): `tenferro-trace` is 14.7x faster than the slowest successful cell (`pytorch-cpu`, 0.302 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 45.5x faster than the slowest successful cell (`tenferro-eager`, 0.475 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=4, shape=`2x2`): `tenferro-trace` is 16.5x faster than the slowest successful cell (`tenferro-eager`, 0.475 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 31.2x faster than the slowest successful cell (`tenferro-eager`, 0.427 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=4, shape=`4x4`): `tenferro-trace` is 14.5x faster than the slowest successful cell (`tenferro-eager`, 0.427 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=4, shape=`8x8`): `jax-cpu` is 29.7x faster than the slowest successful cell (`tenferro-eager`, 0.472 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=4, shape=`8x8`): `tenferro-trace` is 15.6x faster than the slowest successful cell (`tenferro-eager`, 0.472 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 10.5x faster than the slowest successful cell (`pytorch-cpu`, 0.200 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 21.8x faster than the slowest successful cell (`pytorch-cpu`, 0.191 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=4, shape=`8x8`): `jax-cpu` is 15.9x faster than the slowest successful cell (`pytorch-cpu`, 0.234 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_backward` (f64, threads=4, shape=`2x2,rhs=1`): `jax-cpu` is 14.0x faster than the slowest successful cell (`tenferro-eager`, 0.161 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`2x2,rhs=1`): `jax-cpu` is 17.1x faster than the slowest successful cell (`pytorch-cpu`, 0.191 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`2x2,rhs=1`): `tenferro-trace` is 12.2x faster than the slowest successful cell (`pytorch-cpu`, 0.191 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`4x4,rhs=1`): `jax-cpu` is 23.3x faster than the slowest successful cell (`pytorch-cpu`, 0.206 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`4x4,rhs=1`): `tenferro-trace` is 13.0x faster than the slowest successful cell (`pytorch-cpu`, 0.206 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`8x8,rhs=1`): `jax-cpu` is 23.9x faster than the slowest successful cell (`pytorch-cpu`, 0.201 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`8x8,rhs=1`): `tenferro-trace` is 12.2x faster than the slowest successful cell (`pytorch-cpu`, 0.201 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_vjp` (f64, threads=4, shape=`4x4,rhs=1`): `jax-cpu` is 16.2x faster than the slowest successful cell (`pytorch-cpu`, 0.131 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_vjp` (f64, threads=4, shape=`8x8,rhs=1`): `jax-cpu` is 10.0x faster than the slowest successful cell (`pytorch-cpu`, 0.087 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/qr` (f64, threads=4, shape=`2x2`): `tenferro-trace` is 18.3x faster than the slowest successful cell (`pytorch-cpu`, 0.047 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/qr` (f64, threads=4, shape=`4x4`): `tenferro-eager` is 14.0x faster than the slowest successful cell (`pytorch-cpu`, 0.052 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/qr` (f64, threads=4, shape=`4x4`): `tenferro-trace` is 18.4x faster than the slowest successful cell (`pytorch-cpu`, 0.052 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/qr` (f64, threads=4, shape=`8x8`): `tenferro-eager` is 10.3x faster than the slowest successful cell (`pytorch-cpu`, 0.048 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/qr` (f64, threads=4, shape=`8x8`): `tenferro-trace` is 13.1x faster than the slowest successful cell (`pytorch-cpu`, 0.048 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

### Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

No cell exceeded the conservative physical bound by more than 10x.
