# CPU Benchmark Results

- Target profile: `mac-cpu`
- tenferro-rs commit: `1ba9f33521691170c763dfce9b6c9bb56ca523c2`
- Benchmark commit: `d6cec71db99b06c18cedb6c1ed29639e47bfa54f`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/mac-cpu/cpu/einsum/20261128_172354/cpu_ops_report.md`.


- Suite: `cpu/cpu_ops`
- Target profile: `mac-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/mac-cpu/cpu/einsum/20261128_172354/run.yaml`
- Timestamp: `2026-11-28T17:23:55.056266+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one CPU ops run under `data/results/mac-cpu/cpu/einsum/20261128_172354`.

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
- Performance levels: `Standard: 3 physical / 3 logical (L1i 128 KiB, L1d 64 KiB, L2 4 MiB, 3 CPUs/L2)`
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


- CSV: `data/results/mac-cpu/cpu/einsum/20261128_172354/cpu_ops_t1_20261128_172354.csv`

### CPU Benchmark Items

Small rows use time/memory-bounded batches, normalized per operation. Tenferro eager/trace share a CPU execution scope outside timing. Eager primal and backward rows reuse a borrowed session entered before sampling. A backward row times the forward pass plus `EagerTensor::backward` run through that session's engine, one operation per sample; its gradients are checked against scalar references before timing, and accumulated gradients are cleared after every sample, outside timing. Raw JSONL records contain batch durations and operation counts.

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| batched | `batched_eigh` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.007 ± 0.001 | 0.007 ± 0.001 | 0.010 ± 0.001 | 0.015 ± 0.001 | - | - |
| batched | `batched_eigh` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.021 ± 0.000 | 0.024 ± 0.001 | 0.030 ± 0.010 | 0.042 ± 0.002 | - | - |
| batched | `batched_eigh` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.025 ± 0.002 | 0.029 ± 0.001 | 0.026 ± 0.003 | 0.034 ± 0.004 | - | - |
| batched | `batched_eigh` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.116 ± 0.010 | 0.096 ± 0.002 | 0.140 ± 0.032 | 0.122 ± 0.076 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.004 ± 0.000 | 0.003 ± 0.000 | 0.008 ± 0.001 | 0.101 ± 0.083 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.011 ± 0.004 | 0.129 ± 0.073 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `4x4xbatch1024 (native batch layout)` | - | 0.041 ± 0.003 | 0.040 ± 0.001 | 0.038 ± 0.003 | 0.187 ± 0.113 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.005 ± 0.000 | 0.004 ± 0.002 | 0.010 ± 0.001 | 0.091 ± 0.011 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.005 ± 0.000 | 0.005 ± 0.001 | 0.012 ± 0.002 | 0.114 ± 0.017 | - | - |
| batched | `batched_qr` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.006 ± 0.000 | 0.005 ± 0.000 | 0.008 ± 0.001 | 0.013 ± 0.001 | - | - |
| batched | `batched_qr` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.013 ± 0.001 | 0.014 ± 0.000 | 0.022 ± 0.004 | 0.030 ± 0.002 | - | - |
| batched | `batched_qr` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.009 ± 0.001 | 0.011 ± 0.003 | 0.013 ± 0.002 | 0.017 ± 0.002 | - | - |
| batched | `batched_qr` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.039 ± 0.002 | 0.032 ± 0.000 | 0.064 ± 0.041 | 0.051 ± 0.012 | - | - |
| batched | `batched_solve` | f64 | 1 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.006 ± 0.001 | 0.005 ± 0.000 | 0.015 ± 0.002 | 0.009 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.010 ± 0.002 | 0.011 ± 0.001 | 0.021 ± 0.008 | 0.014 ± 0.001 | - | - |
| batched | `batched_solve` | f64 | 1 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.006 ± 0.000 | 0.010 ± 0.004 | 0.015 ± 0.003 | 0.013 ± 0.002 | - | - |
| batched | `batched_solve` | f64 | 1 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.022 ± 0.001 | 0.014 ± 0.001 | 0.025 ± 0.005 | 0.025 ± 0.004 | - | - |
| batched | `batched_svd` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.012 ± 0.000 | 0.012 ± 0.000 | 0.017 ± 0.002 | 0.046 ± 0.013 | - | - |
| batched | `batched_svd` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.036 ± 0.005 | 0.038 ± 0.006 | 0.062 ± 0.012 | 0.178 ± 0.065 | - | - |
| batched | `batched_svd` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.036 ± 0.001 | 0.046 ± 0.015 | 0.054 ± 0.013 | 0.069 ± 0.002 | - | - |
| batched | `batched_svd` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.157 ± 0.035 | 0.152 ± 0.007 | 0.250 ± 0.210 | 0.267 ± 0.023 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.050 ± 0.006 | 0.009 ± 0.000 | 0.067 ± 0.051 | 0.009 ± 0.002 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.063 ± 0.008 | 0.015 ± 0.012 | 0.105 ± 0.042 | 0.010 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.036 ± 0.001 | 0.013 ± 0.005 | 0.065 ± 0.019 | 0.017 ± 0.007 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.072 ± 0.005 | 0.018 ± 0.001 | 0.090 ± 0.004 | 0.028 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.065 ± 0.001 | 0.030 ± 0.004 | 0.069 ± 0.015 | 0.013 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.056 ± 0.011 | 0.048 ± 0.010 | 0.095 ± 0.037 | 0.025 ± 0.012 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.049 ± 0.008 | 0.035 ± 0.011 | 0.059 ± 0.021 | 0.018 ± 0.029 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.094 ± 0.006 | 0.062 ± 0.001 | 0.103 ± 0.043 | 0.029 ± 0.009 | - | - |
| large | `eigh` | f64 | 1 | `64x64` | - | 0.270 ± 0.160 | 0.302 ± 0.023 | 0.314 ± 0.044 | 0.344 ± 0.026 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `256x256` | - | 15.539 ± 1.049 | 16.153 ± 9.364 | 5.485 ± 0.291 | 7.318 ± 0.726 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `512x512` | - | 97.076 ± 21.069 | 68.949 ± 4.601 | 32.192 ± 0.662 | 42.303 ± 3.932 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `256x256` | - | 11.397 ± 2.579 | 18.019 ± 1.025 | 5.131 ± 0.088 | 7.911 ± 2.314 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `512x512` | - | 72.802 ± 6.177 | 73.790 ± 4.727 | 28.211 ± 0.100 | 42.754 ± 35.547 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 1 | `256x256` | - | 10.715 ± 0.751 | 8.875 ± 7.527 | 2.219 ± 0.176 | 3.308 ± 0.192 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 1 | `512x512` | - | 81.537 ± 12.879 | 35.742 ± 0.859 | 15.795 ± 1.198 | 22.876 ± 3.577 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 1 | `256x256` | - | 9.006 ± 0.573 | 8.484 ± 3.672 | 1.184 ± 0.136 | 3.079 ± 0.292 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 1 | `512x512` | - | 77.815 ± 7.486 | 38.571 ± 7.042 | 9.466 ± 1.230 | 19.735 ± 2.015 | - | - |
| large | `grad_sum_matmul` | f64 | 1 | `64x64` | - | 0.029 ± 0.007 | 0.023 ± 0.001 | 0.010 ± 0.002 | 0.030 ± 0.007 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 1 | `64x64` | - | 0.308 ± 0.004 | 0.067 ± 0.013 | 0.047 ± 0.008 | 0.082 ± 0.043 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 1 | `256x256` | - | 13.998 ± 0.745 | 9.991 ± 1.338 | 2.752 ± 0.238 | 5.017 ± 0.116 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 1 | `512x512` | - | 107.574 ± 2.539 | 63.767 ± 6.748 | 14.296 ± 1.293 | 31.257 ± 2.782 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 1 | `256x256` | - | 12.554 ± 2.618 | 13.172 ± 5.853 | 2.423 ± 0.272 | 4.798 ± 0.299 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 1 | `512x512` | - | 111.328 ± 20.823 | 58.998 ± 3.505 | 15.598 ± 0.751 | 39.844 ± 6.884 | - | - |
| large | `grad_sum_solve_backward` | f64 | 1 | `64x64,rhs=1` | - | 0.066 ± 0.001 | 0.088 ± 0.002 | 0.076 ± 0.011 | 0.045 ± 0.037 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 1 | `256x256,rhs=1` | - | 1.142 ± 0.014 | 1.101 ± 0.863 | 0.494 ± 0.049 | 0.374 ± 0.049 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 1 | `512x512,rhs=1` | - | 6.895 ± 0.160 | 6.773 ± 0.305 | 2.084 ± 0.151 | 1.626 ± 0.146 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 1 | `256x256,rhs=1` | - | 0.798 ± 0.111 | 1.679 ± 3.463 | 0.545 ± 0.043 | 0.397 ± 0.058 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 1 | `512x512,rhs=1` | - | 3.669 ± 0.222 | 6.702 ± 0.492 | 3.039 ± 0.197 | 1.479 ± 0.043 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 1 | `64x64` | - | 0.530 ± 0.009 | 0.801 ± 0.060 | 0.599 ± 0.147 | 0.611 ± 0.122 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `256x256` | - | 27.540 ± 10.270 | 24.507 ± 1.810 | 10.986 ± 1.488 | 11.119 ± 0.093 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `512x512` | - | 196.053 ± 17.741 | 143.616 ± 36.844 | 52.110 ± 2.619 | 82.154 ± 30.240 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `256x256` | - | 14.266 ± 2.437 | 22.495 ± 0.651 | 9.413 ± 0.197 | 11.874 ± 0.872 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `512x512` | - | 102.203 ± 6.429 | 137.626 ± 14.631 | 51.611 ± 6.768 | 80.636 ± 32.466 | - | - |
| large | `matmul` | f64 | 1 | `128x128` | - | 0.116 ± 0.006 | 0.123 ± 0.025 | 0.032 ± 0.009 | 0.124 ± 0.029 | - | - |
| large | `matmul` | f64 | 1 | `256x256` | - | 1.090 ± 0.469 | 0.850 ± 0.075 | 0.247 ± 0.053 | 0.846 ± 0.080 | - | - |
| large | `matmul_rect` | f64 | 1 | `256x1024 * 1024x256` | - | 6.691 ± 6.136 | 3.307 ± 0.234 | 0.671 ± 0.929 | 3.432 ± 0.296 | - | - |
| large | `qr` | f64 | 1 | `64x64` | - | 0.089 ± 0.008 | 0.113 ± 0.103 | 0.067 ± 0.003 | 0.081 ± 0.014 | - | - |
| large | `solve` | f64 | 1 | `64x64,rhs=1` | - | 0.020 ± 0.015 | 0.026 ± 0.001 | 0.031 ± 0.005 | 0.035 ± 0.011 | - | - |
| large | `solve` | f64 | 1 | `64x64,rhs=16` | - | 0.028 ± 0.000 | 0.028 ± 0.005 | 0.048 ± 0.007 | 0.073 ± 0.017 | - | - |
| large | `solve` | f64 | 1 | `64x64,rhs=64` | - | 0.055 ± 0.000 | 0.048 ± 0.004 | 0.109 ± 0.045 | 0.309 ± 0.229 | - | - |
| large | `svd` | f64 | 1 | `64x64` | - | 0.459 ± 0.010 | 0.513 ± 0.017 | 0.401 ± 0.014 | 0.542 ± 0.076 | - | - |
| small | `eigh` | f64 | 1 | `2x2` | - | 0.006 ± 0.003 | 0.005 ± 0.001 | 0.005 ± 0.001 | 0.016 ± 0.008 | - | - |
| small | `eigh` | f64 | 1 | `4x4` | - | 0.005 ± 0.005 | 0.004 ± 0.001 | 0.005 ± 0.001 | 0.011 ± 0.002 | - | - |
| small | `eigh` | f64 | 1 | `8x8` | - | 0.011 ± 0.001 | 0.008 ± 0.001 | 0.009 ± 0.001 | 0.014 ± 0.008 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 1 | `2x2` | - | 0.004 ± 0.002 | 0.008 ± 0.000 | 0.008 ± 0.000 | 0.125 ± 0.086 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 1 | `4x4` | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.011 ± 0.008 | 0.086 ± 0.065 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 1 | `8x8` | - | 0.002 ± 0.001 | 0.009 ± 0.001 | 0.009 ± 0.000 | 0.108 ± 0.041 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `2x2` | - | 0.134 ± 0.075 | 0.017 ± 0.001 | 0.068 ± 0.002 | 0.011 ± 0.007 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `4x4` | - | 0.147 ± 0.029 | 0.021 ± 0.002 | 0.084 ± 0.023 | 0.011 ± 0.005 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `8x8` | - | 0.118 ± 0.016 | 0.029 ± 0.011 | 0.077 ± 0.007 | 0.009 ± 0.002 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `2x2` | - | 0.036 ± 0.015 | 0.017 ± 0.001 | 0.059 ± 0.008 | 0.010 ± 0.009 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `4x4` | - | 0.041 ± 0.002 | 0.021 ± 0.001 | 0.062 ± 0.005 | 0.013 ± 0.003 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `8x8` | - | 0.037 ± 0.005 | 0.027 ± 0.000 | 0.068 ± 0.021 | 0.010 ± 0.001 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 1 | `2x2` | - | 0.684 ± 0.171 | 0.022 ± 0.001 | 0.323 ± 0.192 | 0.009 ± 0.002 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 1 | `4x4` | - | 0.439 ± 0.049 | 0.022 ± 0.001 | 0.105 ± 0.006 | 0.010 ± 0.001 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 1 | `8x8` | - | 0.348 ± 0.039 | 0.022 ± 0.000 | 0.107 ± 0.009 | 0.006 ± 0.002 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 1 | `2x2` | - | 0.108 ± 0.067 | 0.019 ± 0.000 | 0.099 ± 0.260 | 0.010 ± 0.005 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 1 | `4x4` | - | 0.088 ± 0.054 | 0.021 ± 0.011 | 0.081 ± 0.004 | 0.009 ± 0.002 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 1 | `8x8` | - | 0.093 ± 0.102 | 0.025 ± 0.011 | 0.086 ± 0.005 | 0.009 ± 0.007 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 1 | `2x2` | - | 0.088 ± 0.029 | 0.014 ± 0.001 | 0.027 ± 0.005 | 0.010 ± 0.004 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 1 | `4x4` | - | 0.041 ± 0.071 | 0.008 ± 0.001 | 0.027 ± 0.008 | 0.010 ± 0.007 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 1 | `8x8` | - | 0.032 ± 0.001 | 0.012 ± 0.004 | 0.030 ± 0.001 | 0.008 ± 0.002 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 1 | `2x2` | - | 0.897 ± 0.434 | 0.028 ± 0.001 | 0.077 ± 0.002 | 0.013 ± 0.006 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 1 | `4x4` | - | 0.532 ± 0.225 | 0.031 ± 0.022 | 0.078 ± 0.003 | 0.014 ± 0.006 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 1 | `8x8` | - | 0.522 ± 0.431 | 0.037 ± 0.005 | 0.081 ± 0.003 | 0.010 ± 0.001 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 1 | `2x2` | - | 0.067 ± 0.004 | 0.031 ± 0.006 | 0.078 ± 0.003 | 0.010 ± 0.003 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 1 | `4x4` | - | 0.080 ± 0.006 | 0.041 ± 0.015 | 0.106 ± 0.042 | 0.012 ± 0.004 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 1 | `8x8` | - | 0.102 ± 0.047 | 0.031 ± 0.012 | 0.102 ± 0.034 | 0.006 ± 0.006 | - | - |
| small | `grad_sum_solve_backward` | f64 | 1 | `2x2,rhs=1` | - | 0.047 ± 0.008 | 0.024 ± 0.004 | 0.049 ± 0.003 | 0.011 ± 0.008 | - | - |
| small | `grad_sum_solve_backward` | f64 | 1 | `4x4,rhs=1` | - | 0.046 ± 0.006 | 0.030 ± 0.018 | 0.042 ± 0.008 | 0.014 ± 0.004 | - | - |
| small | `grad_sum_solve_backward` | f64 | 1 | `8x8,rhs=1` | - | 0.061 ± 0.001 | 0.024 ± 0.009 | 0.040 ± 0.003 | 0.009 ± 0.005 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 1 | `2x2,rhs=1` | - | 0.082 ± 0.024 | 0.017 ± 0.002 | 0.181 ± 0.083 | 0.009 ± 0.005 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 1 | `4x4,rhs=1` | - | 0.086 ± 0.007 | 0.021 ± 0.010 | 0.172 ± 0.040 | 0.008 ± 0.002 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 1 | `8x8,rhs=1` | - | 0.133 ± 0.033 | 0.017 ± 0.006 | 0.159 ± 0.041 | 0.009 ± 0.002 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 1 | `2x2,rhs=1` | - | 0.069 ± 0.076 | 0.016 ± 0.001 | 0.127 ± 0.121 | 0.010 ± 0.001 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 1 | `4x4,rhs=1` | - | 0.039 ± 0.003 | 0.016 ± 0.001 | 0.076 ± 0.008 | 0.013 ± 0.008 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 1 | `8x8,rhs=1` | - | 0.090 ± 0.051 | 0.018 ± 0.011 | 0.080 ± 0.026 | 0.009 ± 0.002 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 1 | `2x2` | - | 0.040 ± 0.002 | 0.012 ± 0.000 | 0.034 ± 0.003 | 0.021 ± 0.012 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 1 | `4x4` | - | 0.038 ± 0.001 | 0.016 ± 0.001 | 0.068 ± 0.026 | 0.014 ± 0.001 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 1 | `8x8` | - | 0.044 ± 0.001 | 0.025 ± 0.000 | 0.041 ± 0.004 | 0.020 ± 0.002 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `2x2` | - | 0.153 ± 0.027 | 0.013 ± 0.000 | 0.118 ± 0.018 | 0.011 ± 0.003 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `4x4` | - | 0.108 ± 0.011 | 0.016 ± 0.001 | 0.102 ± 0.018 | 0.021 ± 0.008 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `8x8` | - | 0.103 ± 0.028 | 0.026 ± 0.003 | 0.109 ± 0.005 | 0.027 ± 0.011 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `2x2` | - | 0.073 ± 0.056 | 0.012 ± 0.000 | 0.066 ± 0.009 | 0.021 ± 0.011 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `4x4` | - | 0.040 ± 0.022 | 0.021 ± 0.008 | 0.066 ± 0.003 | 0.015 ± 0.002 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `8x8` | - | 0.086 ± 0.018 | 0.025 ± 0.000 | 0.070 ± 0.002 | 0.020 ± 0.002 | - | - |
| small | `matmul` | f64 | 1 | `2x2` | - | 0.004 ± 0.003 | 0.004 ± 0.001 | 0.001 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `matmul` | f64 | 1 | `32x32` | - | 0.006 ± 0.003 | 0.008 ± 0.001 | 0.002 ± 0.001 | 0.013 ± 0.010 | - | - |
| small | `matmul` | f64 | 1 | `4x4` | - | 0.002 ± 0.001 | 0.002 ± 0.000 | 0.001 ± 0.000 | 0.006 ± 0.007 | - | - |
| small | `matmul` | f64 | 1 | `64x64` | - | 0.027 ± 0.034 | 0.022 ± 0.002 | 0.007 ± 0.001 | 0.027 ± 0.005 | - | - |
| small | `matmul` | f64 | 1 | `8x8` | - | 0.003 ± 0.000 | 0.004 ± 0.002 | 0.001 ± 0.000 | 0.007 ± 0.005 | - | - |
| small | `qr` | f64 | 1 | `2x2` | - | 0.003 ± 0.002 | 0.004 ± 0.001 | 0.003 ± 0.001 | 0.012 ± 0.001 | - | - |
| small | `qr` | f64 | 1 | `4x4` | - | 0.004 ± 0.001 | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.009 ± 0.002 | - | - |
| small | `qr` | f64 | 1 | `8x8` | - | 0.007 ± 0.005 | 0.006 ± 0.000 | 0.004 ± 0.001 | 0.010 ± 0.004 | - | - |
| small | `solve` | f64 | 1 | `2x2,rhs=1` | - | 0.004 ± 0.004 | 0.007 ± 0.002 | 0.009 ± 0.001 | 0.013 ± 0.008 | - | - |
| small | `solve` | f64 | 1 | `2x2,rhs=4` | - | 0.004 ± 0.001 | 0.004 ± 0.000 | 0.009 ± 0.000 | 0.007 ± 0.005 | - | - |
| small | `solve` | f64 | 1 | `4x4,rhs=1` | - | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.009 ± 0.000 | 0.007 ± 0.001 | - | - |
| small | `solve` | f64 | 1 | `4x4,rhs=4` | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.010 ± 0.002 | 0.008 ± 0.001 | - | - |
| small | `solve` | f64 | 1 | `8x8,rhs=1` | - | 0.006 ± 0.001 | 0.005 ± 0.000 | 0.009 ± 0.001 | 0.006 ± 0.002 | - | - |
| small | `solve` | f64 | 1 | `8x8,rhs=4` | - | 0.004 ± 0.006 | 0.008 ± 0.000 | 0.009 ± 0.001 | 0.007 ± 0.001 | - | - |
| small | `svd` | f64 | 1 | `2x2` | - | 0.015 ± 0.005 | 0.003 ± 0.001 | 0.006 ± 0.002 | 0.017 ± 0.008 | - | - |
| small | `svd` | f64 | 1 | `4x4` | - | 0.007 ± 0.001 | 0.005 ± 0.000 | 0.018 ± 0.012 | 0.015 ± 0.005 | - | - |
| small | `svd` | f64 | 1 | `8x8` | - | 0.011 ± 0.001 | 0.011 ± 0.002 | 0.015 ± 0.001 | 0.023 ± 0.002 | - | - |

### Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch16 (native batch layout)`): `pytorch-cpu` is 12.0x faster than the slowest successful cell (`jax-cpu`, 0.101 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch16 (native batch layout)`): `tenferro-eager` is 22.5x faster than the slowest successful cell (`jax-cpu`, 0.101 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch16 (native batch layout)`): `tenferro-trace` is 39.2x faster than the slowest successful cell (`jax-cpu`, 0.101 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch64 (native batch layout)`): `pytorch-cpu` is 12.2x faster than the slowest successful cell (`jax-cpu`, 0.129 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch64 (native batch layout)`): `tenferro-eager` is 39.0x faster than the slowest successful cell (`jax-cpu`, 0.129 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch64 (native batch layout)`): `tenferro-trace` is 36.3x faster than the slowest successful cell (`jax-cpu`, 0.129 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch16 (native batch layout)`): `tenferro-eager` is 19.9x faster than the slowest successful cell (`jax-cpu`, 0.091 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch16 (native batch layout)`): `tenferro-trace` is 25.9x faster than the slowest successful cell (`jax-cpu`, 0.091 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch64 (native batch layout)`): `tenferro-eager` is 24.8x faster than the slowest successful cell (`jax-cpu`, 0.114 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch64 (native batch layout)`): `tenferro-trace` is 23.3x faster than the slowest successful cell (`jax-cpu`, 0.114 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=1, shape=`2x2xbatch64 (native batch layout)`): `jax-cpu` is 10.4x faster than the slowest successful cell (`pytorch-cpu`, 0.105 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`2x2`): `pytorch-cpu` is 15.0x faster than the slowest successful cell (`jax-cpu`, 0.125 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`2x2`): `tenferro-eager` is 30.8x faster than the slowest successful cell (`jax-cpu`, 0.125 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`2x2`): `tenferro-trace` is 15.6x faster than the slowest successful cell (`jax-cpu`, 0.125 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`4x4`): `tenferro-eager` is 33.2x faster than the slowest successful cell (`jax-cpu`, 0.086 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`4x4`): `tenferro-trace` is 16.3x faster than the slowest successful cell (`jax-cpu`, 0.086 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`8x8`): `pytorch-cpu` is 12.4x faster than the slowest successful cell (`jax-cpu`, 0.108 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`8x8`): `tenferro-eager` is 45.7x faster than the slowest successful cell (`jax-cpu`, 0.108 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`8x8`): `tenferro-trace` is 11.8x faster than the slowest successful cell (`jax-cpu`, 0.108 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_eigh_jvp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 12.2x faster than the slowest successful cell (`tenferro-eager`, 0.134 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_eigh_jvp` (f64, threads=1, shape=`4x4`): `jax-cpu` is 12.8x faster than the slowest successful cell (`tenferro-eager`, 0.147 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_eigh_jvp` (f64, threads=1, shape=`8x8`): `jax-cpu` is 13.5x faster than the slowest successful cell (`tenferro-eager`, 0.118 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 76.2x faster than the slowest successful cell (`tenferro-eager`, 0.684 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=1, shape=`2x2`): `tenferro-trace` is 31.8x faster than the slowest successful cell (`tenferro-eager`, 0.684 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=1, shape=`4x4`): `jax-cpu` is 43.2x faster than the slowest successful cell (`tenferro-eager`, 0.439 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=1, shape=`4x4`): `tenferro-trace` is 19.8x faster than the slowest successful cell (`tenferro-eager`, 0.439 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=1, shape=`8x8`): `jax-cpu` is 55.4x faster than the slowest successful cell (`tenferro-eager`, 0.348 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=1, shape=`8x8`): `tenferro-trace` is 15.7x faster than the slowest successful cell (`tenferro-eager`, 0.348 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 10.8x faster than the slowest successful cell (`tenferro-eager`, 0.108 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 66.8x faster than the slowest successful cell (`tenferro-eager`, 0.897 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=1, shape=`2x2`): `pytorch-cpu` is 11.7x faster than the slowest successful cell (`tenferro-eager`, 0.897 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=1, shape=`2x2`): `tenferro-trace` is 32.1x faster than the slowest successful cell (`tenferro-eager`, 0.897 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=1, shape=`4x4`): `jax-cpu` is 37.5x faster than the slowest successful cell (`tenferro-eager`, 0.532 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=1, shape=`4x4`): `tenferro-trace` is 17.2x faster than the slowest successful cell (`tenferro-eager`, 0.532 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=1, shape=`8x8`): `jax-cpu` is 50.7x faster than the slowest successful cell (`tenferro-eager`, 0.522 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=1, shape=`8x8`): `tenferro-trace` is 14.1x faster than the slowest successful cell (`tenferro-eager`, 0.522 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=1, shape=`8x8`): `jax-cpu` is 17.9x faster than the slowest successful cell (`tenferro-eager`, 0.102 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`2x2,rhs=1`): `jax-cpu` is 19.1x faster than the slowest successful cell (`pytorch-cpu`, 0.181 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`2x2,rhs=1`): `tenferro-trace` is 10.6x faster than the slowest successful cell (`pytorch-cpu`, 0.181 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`4x4,rhs=1`): `jax-cpu` is 22.0x faster than the slowest successful cell (`pytorch-cpu`, 0.172 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`8x8,rhs=1`): `jax-cpu` is 17.0x faster than the slowest successful cell (`pytorch-cpu`, 0.159 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_vjp` (f64, threads=1, shape=`2x2,rhs=1`): `jax-cpu` is 12.2x faster than the slowest successful cell (`pytorch-cpu`, 0.127 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_vjp` (f64, threads=1, shape=`8x8,rhs=1`): `jax-cpu` is 10.1x faster than the slowest successful cell (`tenferro-eager`, 0.090 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_jvp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 13.5x faster than the slowest successful cell (`tenferro-eager`, 0.153 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_jvp` (f64, threads=1, shape=`2x2`): `tenferro-trace` is 11.9x faster than the slowest successful cell (`tenferro-eager`, 0.153 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

### Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

No cell exceeded the conservative physical bound by more than 10x.

## Threads: 4

Source report: `data/results/mac-cpu/cpu/einsum/20261128_180552/cpu_ops_report.md`.


- Suite: `cpu/cpu_ops`
- Target profile: `mac-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/mac-cpu/cpu/einsum/20261128_180552/run.yaml`
- Timestamp: `2026-11-28T18:05:52.493977+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one CPU ops run under `data/results/mac-cpu/cpu/einsum/20261128_180552`.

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
- Performance levels: `Standard: 3 physical / 3 logical (L1i 128 KiB, L1d 64 KiB, L2 4 MiB, 3 CPUs/L2)`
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


- CSV: `data/results/mac-cpu/cpu/einsum/20261128_180552/cpu_ops_t4_20261128_180552.csv`

### CPU Benchmark Items

Small rows use time/memory-bounded batches, normalized per operation. Tenferro eager/trace share a CPU execution scope outside timing. Eager primal and backward rows reuse a borrowed session entered before sampling. A backward row times the forward pass plus `EagerTensor::backward` run through that session's engine, one operation per sample; its gradients are checked against scalar references before timing, and accumulated gradients are cleared after every sample, outside timing. Raw JSONL records contain batch durations and operation counts.

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| batched | `batched_eigh` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.012 ± 0.005 | 0.012 ± 0.008 | 0.010 ± 0.003 | 0.018 ± 0.004 | - | - |
| batched | `batched_eigh` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.035 ± 0.011 | 0.022 ± 0.003 | 0.023 ± 0.004 | 0.062 ± 0.009 | - | - |
| batched | `batched_eigh` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.029 ± 0.004 | 0.029 ± 0.006 | 0.031 ± 0.008 | 0.043 ± 0.005 | - | - |
| batched | `batched_eigh` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.124 ± 0.031 | 0.094 ± 0.002 | 0.092 ± 0.053 | 0.125 ± 0.011 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.003 ± 0.001 | 0.003 ± 0.000 | 0.010 ± 0.002 | 0.088 ± 0.031 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.012 ± 0.006 | 0.119 ± 0.077 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `4x4xbatch1024 (native batch layout)` | - | 0.038 ± 0.005 | 0.041 ± 0.026 | 0.082 ± 0.038 | 0.194 ± 0.152 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.003 ± 0.000 | 0.005 ± 0.002 | 0.009 ± 0.001 | 0.117 ± 0.006 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.009 ± 0.002 | 0.005 ± 0.001 | 0.011 ± 0.004 | 0.099 ± 0.012 | - | - |
| batched | `batched_qr` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.009 ± 0.005 | 0.007 ± 0.001 | 0.058 ± 0.027 | 0.013 ± 0.003 | - | - |
| batched | `batched_qr` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.019 ± 0.008 | 0.015 ± 0.002 | 0.064 ± 0.015 | 0.032 ± 0.009 | - | - |
| batched | `batched_qr` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.011 ± 0.003 | 0.011 ± 0.003 | 0.039 ± 0.006 | 0.023 ± 0.010 | - | - |
| batched | `batched_qr` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.033 ± 0.004 | 0.028 ± 0.005 | 0.065 ± 0.009 | 0.060 ± 0.012 | - | - |
| batched | `batched_solve` | f64 | 4 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.006 ± 0.004 | 0.013 ± 0.005 | 0.052 ± 0.028 | 0.010 ± 0.003 | - | - |
| batched | `batched_solve` | f64 | 4 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.011 ± 0.001 | 0.011 ± 0.002 | 0.092 ± 0.010 | 0.026 ± 0.021 | - | - |
| batched | `batched_solve` | f64 | 4 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.008 ± 0.008 | 0.007 ± 0.001 | 0.041 ± 0.017 | 0.014 ± 0.005 | - | - |
| batched | `batched_solve` | f64 | 4 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.017 ± 0.011 | 0.014 ± 0.001 | 0.099 ± 0.046 | 0.043 ± 0.019 | - | - |
| batched | `batched_svd` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.017 ± 0.005 | 0.015 ± 0.004 | 0.015 ± 0.004 | 0.045 ± 0.010 | - | - |
| batched | `batched_svd` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.041 ± 0.033 | 0.041 ± 0.012 | 0.054 ± 0.031 | 0.195 ± 0.063 | - | - |
| batched | `batched_svd` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.047 ± 0.004 | 0.051 ± 0.007 | 0.044 ± 0.001 | 0.087 ± 0.005 | - | - |
| batched | `batched_svd` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.169 ± 0.018 | 0.153 ± 0.014 | 0.183 ± 0.010 | 0.279 ± 0.007 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.037 ± 0.034 | 0.018 ± 0.003 | 0.065 ± 0.011 | 0.009 ± 0.003 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.041 ± 0.003 | 0.013 ± 0.001 | 0.076 ± 0.035 | 0.008 ± 0.002 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.042 ± 0.019 | 0.011 ± 0.001 | 0.057 ± 0.004 | 0.023 ± 0.013 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.124 ± 0.002 | 0.017 ± 0.001 | 0.083 ± 0.013 | 0.077 ± 0.026 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.059 ± 0.027 | 0.035 ± 0.017 | 0.139 ± 0.045 | 0.016 ± 0.003 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.165 ± 0.097 | 0.048 ± 0.003 | 0.212 ± 0.109 | 0.020 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.052 ± 0.010 | 0.036 ± 0.002 | 0.165 ± 0.051 | 0.027 ± 0.016 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.163 ± 0.002 | 0.077 ± 0.021 | 0.141 ± 0.065 | 0.041 ± 0.008 | - | - |
| large | `eigh` | f64 | 4 | `64x64` | - | 0.356 ± 0.039 | 0.330 ± 0.057 | 0.316 ± 0.008 | 0.346 ± 0.029 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `256x256` | - | 28.483 ± 4.859 | 15.832 ± 4.854 | 6.041 ± 0.276 | 6.532 ± 1.388 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `512x512` | - | 131.967 ± 16.818 | 87.008 ± 8.675 | 33.862 ± 10.153 | 39.596 ± 8.232 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `256x256` | - | 15.167 ± 2.565 | 15.787 ± 5.631 | 6.076 ± 1.154 | 7.690 ± 4.852 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `512x512` | - | 65.040 ± 6.994 | 82.200 ± 16.941 | 30.865 ± 10.546 | 35.967 ± 2.400 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 4 | `256x256` | - | 15.636 ± 1.474 | 6.111 ± 2.303 | 5.098 ± 2.559 | 4.580 ± 1.400 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 4 | `512x512` | - | 74.656 ± 16.534 | 41.369 ± 7.454 | 28.927 ± 8.486 | 13.118 ± 1.925 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 4 | `256x256` | - | 17.085 ± 12.767 | 8.236 ± 5.493 | 2.638 ± 0.541 | 2.156 ± 0.554 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 4 | `512x512` | - | 58.522 ± 6.333 | 34.611 ± 11.692 | 19.670 ± 5.033 | 10.948 ± 3.178 | - | - |
| large | `grad_sum_matmul` | f64 | 4 | `64x64` | - | 0.079 ± 0.056 | 0.036 ± 0.006 | 0.010 ± 0.001 | 0.036 ± 0.009 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 4 | `64x64` | - | 0.233 ± 0.186 | 0.089 ± 0.030 | 0.046 ± 0.012 | 0.083 ± 0.023 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 4 | `256x256` | - | 21.422 ± 4.985 | 10.597 ± 7.542 | 3.836 ± 0.881 | 3.455 ± 0.147 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 4 | `512x512` | - | 96.565 ± 7.972 | 56.755 ± 3.888 | 14.757 ± 1.074 | 17.442 ± 5.628 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 4 | `256x256` | - | 15.367 ± 2.958 | 10.032 ± 2.443 | 3.335 ± 0.341 | 4.366 ± 1.615 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 4 | `512x512` | - | 76.323 ± 6.498 | 56.433 ± 7.623 | 18.044 ± 3.526 | 30.691 ± 10.525 | - | - |
| large | `grad_sum_solve_backward` | f64 | 4 | `64x64,rhs=1` | - | 0.111 ± 0.015 | 0.092 ± 0.011 | 0.069 ± 0.010 | 0.063 ± 0.022 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 4 | `256x256,rhs=1` | - | 2.563 ± 0.247 | 2.680 ± 1.760 | 0.727 ± 0.873 | 0.390 ± 0.031 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 4 | `512x512,rhs=1` | - | 10.895 ± 2.735 | 6.835 ± 1.364 | 2.615 ± 0.586 | 1.503 ± 0.234 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 4 | `256x256,rhs=1` | - | 1.278 ± 1.071 | 1.954 ± 2.002 | 0.946 ± 0.365 | 0.710 ± 0.238 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 4 | `512x512,rhs=1` | - | 4.573 ± 0.975 | 7.268 ± 1.797 | 4.124 ± 0.711 | 1.315 ± 0.020 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 4 | `64x64` | - | 0.958 ± 0.167 | 1.204 ± 0.272 | 0.443 ± 0.019 | 0.791 ± 0.342 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `256x256` | - | 40.812 ± 10.940 | 33.941 ± 15.302 | 10.169 ± 0.534 | 10.413 ± 1.140 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `512x512` | - | 292.231 ± 34.078 | 153.894 ± 31.129 | 73.277 ± 13.103 | 63.518 ± 13.269 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `256x256` | - | 20.492 ± 1.545 | 26.920 ± 6.784 | 9.363 ± 2.132 | 9.454 ± 0.252 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `512x512` | - | 138.178 ± 19.897 | 124.185 ± 12.118 | 59.277 ± 7.385 | 58.635 ± 2.812 | - | - |
| large | `matmul` | f64 | 4 | `128x128` | - | 0.227 ± 0.080 | 0.171 ± 0.025 | 0.027 ± 0.006 | 0.184 ± 0.110 | - | - |
| large | `matmul` | f64 | 4 | `256x256` | - | 0.872 ± 0.221 | 0.633 ± 0.229 | 0.180 ± 0.023 | 0.622 ± 0.364 | - | - |
| large | `matmul_rect` | f64 | 4 | `256x1024 * 1024x256` | - | 2.945 ± 0.350 | 2.785 ± 0.771 | 0.680 ± 0.076 | 2.181 ± 0.871 | - | - |
| large | `qr` | f64 | 4 | `64x64` | - | 0.121 ± 0.017 | 0.100 ± 0.046 | 0.113 ± 0.013 | 0.083 ± 0.007 | - | - |
| large | `solve` | f64 | 4 | `64x64,rhs=1` | - | 0.029 ± 0.007 | 0.027 ± 0.007 | 0.051 ± 0.030 | 0.047 ± 0.024 | - | - |
| large | `solve` | f64 | 4 | `64x64,rhs=16` | - | 0.030 ± 0.012 | 0.033 ± 0.012 | 0.054 ± 0.051 | 0.066 ± 0.017 | - | - |
| large | `solve` | f64 | 4 | `64x64,rhs=64` | - | 0.056 ± 0.000 | 0.049 ± 0.006 | 0.122 ± 0.033 | 0.238 ± 0.032 | - | - |
| large | `svd` | f64 | 4 | `64x64` | - | 0.564 ± 0.140 | 0.524 ± 0.095 | 0.396 ± 0.009 | 0.471 ± 0.014 | - | - |
| small | `eigh` | f64 | 4 | `2x2` | - | 0.007 ± 0.002 | 0.004 ± 0.002 | 0.005 ± 0.004 | 0.007 ± 0.000 | - | - |
| small | `eigh` | f64 | 4 | `4x4` | - | 0.006 ± 0.001 | 0.007 ± 0.001 | 0.006 ± 0.003 | 0.009 ± 0.005 | - | - |
| small | `eigh` | f64 | 4 | `8x8` | - | 0.012 ± 0.003 | 0.011 ± 0.001 | 0.008 ± 0.000 | 0.017 ± 0.004 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 4 | `2x2` | - | 0.006 ± 0.001 | 0.005 ± 0.002 | 0.009 ± 0.003 | 0.072 ± 0.007 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 4 | `4x4` | - | 0.004 ± 0.002 | 0.007 ± 0.003 | 0.009 ± 0.001 | 0.086 ± 0.021 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 4 | `8x8` | - | 0.006 ± 0.002 | 0.006 ± 0.000 | 0.009 ± 0.000 | 0.088 ± 0.004 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `2x2` | - | 0.145 ± 0.045 | 0.025 ± 0.009 | 0.087 ± 0.078 | 0.008 ± 0.004 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `4x4` | - | 0.182 ± 0.109 | 0.022 ± 0.013 | 0.090 ± 0.019 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `8x8` | - | 0.142 ± 0.021 | 0.039 ± 0.009 | 0.085 ± 0.001 | 0.018 ± 0.009 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `2x2` | - | 0.048 ± 0.016 | 0.027 ± 0.011 | 0.066 ± 0.037 | 0.008 ± 0.001 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `4x4` | - | 0.048 ± 0.008 | 0.027 ± 0.008 | 0.081 ± 0.041 | 0.010 ± 0.001 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `8x8` | - | 0.048 ± 0.024 | 0.037 ± 0.012 | 0.075 ± 0.024 | 0.020 ± 0.004 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 4 | `2x2` | - | 0.751 ± 0.234 | 0.049 ± 0.016 | 0.390 ± 0.231 | 0.008 ± 0.004 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 4 | `4x4` | - | 0.554 ± 1.046 | 0.033 ± 0.016 | 0.325 ± 0.032 | 0.009 ± 0.001 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 4 | `8x8` | - | 0.479 ± 0.113 | 0.027 ± 0.004 | 0.466 ± 0.292 | 0.006 ± 0.002 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 4 | `2x2` | - | 0.149 ± 0.056 | 0.028 ± 0.030 | 0.148 ± 0.032 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 4 | `4x4` | - | 0.087 ± 0.033 | 0.020 ± 0.006 | 0.261 ± 0.109 | 0.009 ± 0.001 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 4 | `8x8` | - | 0.149 ± 0.036 | 0.029 ± 0.002 | 0.238 ± 0.028 | 0.006 ± 0.000 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 4 | `2x2` | - | 0.036 ± 0.007 | 0.011 ± 0.003 | 0.026 ± 0.009 | 0.011 ± 0.007 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 4 | `4x4` | - | 0.037 ± 0.198 | 0.008 ± 0.001 | 0.027 ± 0.003 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 4 | `8x8` | - | 0.035 ± 0.004 | 0.007 ± 0.001 | 0.032 ± 0.002 | 0.008 ± 0.003 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 4 | `2x2` | - | 0.804 ± 0.378 | 0.037 ± 0.015 | 0.173 ± 0.019 | 0.008 ± 0.002 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 4 | `4x4` | - | 0.743 ± 0.431 | 0.046 ± 0.039 | 0.338 ± 0.288 | 0.010 ± 0.002 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 4 | `8x8` | - | 0.479 ± 0.059 | 0.038 ± 0.004 | 0.143 ± 0.016 | 0.013 ± 0.009 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 4 | `2x2` | - | 0.129 ± 0.032 | 0.034 ± 0.013 | 0.203 ± 0.088 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 4 | `4x4` | - | 0.114 ± 0.085 | 0.054 ± 0.013 | 0.379 ± 0.240 | 0.010 ± 0.001 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 4 | `8x8` | - | 0.136 ± 0.031 | 0.045 ± 0.003 | 0.190 ± 0.060 | 0.008 ± 0.001 | - | - |
| small | `grad_sum_solve_backward` | f64 | 4 | `2x2,rhs=1` | - | 0.228 ± 0.130 | 0.034 ± 0.023 | 0.040 ± 0.005 | 0.010 ± 0.002 | - | - |
| small | `grad_sum_solve_backward` | f64 | 4 | `4x4,rhs=1` | - | 0.050 ± 0.023 | 0.036 ± 0.014 | 0.044 ± 0.003 | 0.009 ± 0.002 | - | - |
| small | `grad_sum_solve_backward` | f64 | 4 | `8x8,rhs=1` | - | 0.064 ± 0.005 | 0.025 ± 0.006 | 0.041 ± 0.005 | 0.011 ± 0.002 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 4 | `2x2,rhs=1` | - | 0.173 ± 0.078 | 0.029 ± 0.011 | 0.264 ± 0.262 | 0.008 ± 0.001 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 4 | `4x4,rhs=1` | - | 0.081 ± 0.004 | 0.017 ± 0.002 | 0.207 ± 0.048 | 0.008 ± 0.001 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 4 | `8x8,rhs=1` | - | 0.124 ± 0.068 | 0.022 ± 0.002 | 0.159 ± 0.013 | 0.008 ± 0.002 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 4 | `2x2,rhs=1` | - | 0.077 ± 0.068 | 0.022 ± 0.005 | 0.106 ± 0.075 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 4 | `4x4,rhs=1` | - | 0.050 ± 0.020 | 0.027 ± 0.010 | 0.087 ± 0.007 | 0.010 ± 0.001 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 4 | `8x8,rhs=1` | - | 0.054 ± 0.012 | 0.023 ± 0.014 | 0.076 ± 0.001 | 0.010 ± 0.003 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 4 | `2x2` | - | 0.129 ± 0.048 | 0.016 ± 0.006 | 0.036 ± 0.009 | 0.016 ± 0.007 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 4 | `4x4` | - | 0.041 ± 0.005 | 0.021 ± 0.009 | 0.041 ± 0.007 | 0.013 ± 0.002 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 4 | `8x8` | - | 0.070 ± 0.006 | 0.030 ± 0.000 | 0.055 ± 0.029 | 0.021 ± 0.003 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `2x2` | - | 0.142 ± 0.043 | 0.015 ± 0.002 | 0.098 ± 0.128 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `4x4` | - | 0.177 ± 0.087 | 0.029 ± 0.006 | 0.110 ± 0.018 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `8x8` | - | 0.142 ± 0.009 | 0.030 ± 0.007 | 0.111 ± 0.013 | 0.019 ± 0.002 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `2x2` | - | 0.073 ± 0.011 | 0.016 ± 0.006 | 0.066 ± 0.014 | 0.010 ± 0.001 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `4x4` | - | 0.078 ± 0.042 | 0.016 ± 0.005 | 0.084 ± 0.015 | 0.013 ± 0.002 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `8x8` | - | 0.069 ± 0.033 | 0.028 ± 0.002 | 0.071 ± 0.002 | 0.021 ± 0.001 | - | - |
| small | `matmul` | f64 | 4 | `2x2` | - | 0.005 ± 0.003 | 0.003 ± 0.002 | 0.001 ± 0.000 | 0.005 ± 0.000 | - | - |
| small | `matmul` | f64 | 4 | `32x32` | - | 0.012 ± 0.003 | 0.007 ± 0.003 | 0.002 ± 0.000 | 0.006 ± 0.002 | - | - |
| small | `matmul` | f64 | 4 | `4x4` | - | 0.004 ± 0.002 | 0.004 ± 0.002 | 0.001 ± 0.000 | 0.005 ± 0.001 | - | - |
| small | `matmul` | f64 | 4 | `64x64` | - | 0.038 ± 0.017 | 0.025 ± 0.005 | 0.008 ± 0.003 | 0.046 ± 0.030 | - | - |
| small | `matmul` | f64 | 4 | `8x8` | - | 0.004 ± 0.002 | 0.003 ± 0.000 | 0.001 ± 0.000 | 0.007 ± 0.004 | - | - |
| small | `qr` | f64 | 4 | `2x2` | - | 0.010 ± 0.003 | 0.003 ± 0.002 | 0.043 ± 0.011 | 0.009 ± 0.003 | - | - |
| small | `qr` | f64 | 4 | `4x4` | - | 0.009 ± 0.003 | 0.005 ± 0.001 | 0.043 ± 0.009 | 0.007 ± 0.000 | - | - |
| small | `qr` | f64 | 4 | `8x8` | - | 0.005 ± 0.002 | 0.004 ± 0.000 | 0.034 ± 0.005 | 0.014 ± 0.006 | - | - |
| small | `solve` | f64 | 4 | `2x2,rhs=1` | - | 0.008 ± 0.002 | 0.005 ± 0.002 | 0.009 ± 0.001 | 0.006 ± 0.001 | - | - |
| small | `solve` | f64 | 4 | `2x2,rhs=4` | - | 0.008 ± 0.003 | 0.005 ± 0.000 | 0.009 ± 0.010 | 0.007 ± 0.002 | - | - |
| small | `solve` | f64 | 4 | `4x4,rhs=1` | - | 0.006 ± 0.001 | 0.010 ± 0.001 | 0.008 ± 0.000 | 0.006 ± 0.003 | - | - |
| small | `solve` | f64 | 4 | `4x4,rhs=4` | - | 0.006 ± 0.001 | 0.007 ± 0.005 | 0.008 ± 0.000 | 0.007 ± 0.001 | - | - |
| small | `solve` | f64 | 4 | `8x8,rhs=1` | - | 0.007 ± 0.001 | 0.006 ± 0.003 | 0.009 ± 0.003 | 0.006 ± 0.001 | - | - |
| small | `solve` | f64 | 4 | `8x8,rhs=4` | - | 0.006 ± 0.002 | 0.006 ± 0.000 | 0.009 ± 0.005 | 0.007 ± 0.001 | - | - |
| small | `svd` | f64 | 4 | `2x2` | - | 0.010 ± 0.008 | 0.004 ± 0.002 | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| small | `svd` | f64 | 4 | `4x4` | - | 0.013 ± 0.005 | 0.007 ± 0.003 | 0.010 ± 0.003 | 0.016 ± 0.005 | - | - |
| small | `svd` | f64 | 4 | `8x8` | - | 0.017 ± 0.005 | 0.012 ± 0.001 | 0.015 ± 0.001 | 0.025 ± 0.002 | - | - |

### Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch16 (native batch layout)`): `tenferro-eager` is 32.7x faster than the slowest successful cell (`jax-cpu`, 0.088 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch16 (native batch layout)`): `tenferro-trace` is 25.2x faster than the slowest successful cell (`jax-cpu`, 0.088 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch64 (native batch layout)`): `tenferro-eager` is 32.7x faster than the slowest successful cell (`jax-cpu`, 0.119 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch64 (native batch layout)`): `tenferro-trace` is 30.4x faster than the slowest successful cell (`jax-cpu`, 0.119 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch16 (native batch layout)`): `pytorch-cpu` is 12.8x faster than the slowest successful cell (`jax-cpu`, 0.117 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch16 (native batch layout)`): `tenferro-eager` is 34.7x faster than the slowest successful cell (`jax-cpu`, 0.117 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch16 (native batch layout)`): `tenferro-trace` is 25.0x faster than the slowest successful cell (`jax-cpu`, 0.117 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch64 (native batch layout)`): `tenferro-eager` is 11.3x faster than the slowest successful cell (`jax-cpu`, 0.099 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch64 (native batch layout)`): `tenferro-trace` is 21.9x faster than the slowest successful cell (`jax-cpu`, 0.099 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_solve_backward` (f64, threads=4, shape=`2x2xbatch64 (native batch layout),rhs=1`): `jax-cpu` is 10.8x faster than the slowest successful cell (`pytorch-cpu`, 0.212 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`2x2`): `tenferro-eager` is 12.3x faster than the slowest successful cell (`jax-cpu`, 0.072 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`2x2`): `tenferro-trace` is 13.6x faster than the slowest successful cell (`jax-cpu`, 0.072 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`4x4`): `pytorch-cpu` is 10.1x faster than the slowest successful cell (`jax-cpu`, 0.086 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`4x4`): `tenferro-eager` is 20.7x faster than the slowest successful cell (`jax-cpu`, 0.086 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`4x4`): `tenferro-trace` is 11.6x faster than the slowest successful cell (`jax-cpu`, 0.086 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`8x8`): `pytorch-cpu` is 10.1x faster than the slowest successful cell (`jax-cpu`, 0.088 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`8x8`): `tenferro-eager` is 14.6x faster than the slowest successful cell (`jax-cpu`, 0.088 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`8x8`): `tenferro-trace` is 15.1x faster than the slowest successful cell (`jax-cpu`, 0.088 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_eigh_jvp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 18.8x faster than the slowest successful cell (`tenferro-eager`, 0.145 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_eigh_jvp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 17.8x faster than the slowest successful cell (`tenferro-eager`, 0.182 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 91.9x faster than the slowest successful cell (`tenferro-eager`, 0.751 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`2x2`): `tenferro-trace` is 15.4x faster than the slowest successful cell (`tenferro-eager`, 0.751 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 59.6x faster than the slowest successful cell (`tenferro-eager`, 0.554 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`4x4`): `tenferro-trace` is 16.8x faster than the slowest successful cell (`tenferro-eager`, 0.554 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`8x8`): `jax-cpu` is 84.9x faster than the slowest successful cell (`tenferro-eager`, 0.479 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`8x8`): `tenferro-trace` is 17.5x faster than the slowest successful cell (`tenferro-eager`, 0.479 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 18.3x faster than the slowest successful cell (`tenferro-eager`, 0.149 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 29.7x faster than the slowest successful cell (`pytorch-cpu`, 0.261 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=4, shape=`4x4`): `tenferro-trace` is 13.4x faster than the slowest successful cell (`pytorch-cpu`, 0.261 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=4, shape=`8x8`): `jax-cpu` is 40.9x faster than the slowest successful cell (`pytorch-cpu`, 0.238 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 96.4x faster than the slowest successful cell (`tenferro-eager`, 0.804 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=4, shape=`2x2`): `tenferro-trace` is 21.7x faster than the slowest successful cell (`tenferro-eager`, 0.804 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 76.2x faster than the slowest successful cell (`tenferro-eager`, 0.743 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=4, shape=`4x4`): `tenferro-trace` is 16.0x faster than the slowest successful cell (`tenferro-eager`, 0.743 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=4, shape=`8x8`): `jax-cpu` is 37.0x faster than the slowest successful cell (`tenferro-eager`, 0.479 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=4, shape=`8x8`): `tenferro-trace` is 12.5x faster than the slowest successful cell (`tenferro-eager`, 0.479 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 25.1x faster than the slowest successful cell (`pytorch-cpu`, 0.203 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 38.4x faster than the slowest successful cell (`pytorch-cpu`, 0.379 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=4, shape=`8x8`): `jax-cpu` is 24.9x faster than the slowest successful cell (`pytorch-cpu`, 0.190 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_backward` (f64, threads=4, shape=`2x2,rhs=1`): `jax-cpu` is 22.0x faster than the slowest successful cell (`tenferro-eager`, 0.228 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`2x2,rhs=1`): `jax-cpu` is 34.1x faster than the slowest successful cell (`pytorch-cpu`, 0.264 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`4x4,rhs=1`): `jax-cpu` is 26.0x faster than the slowest successful cell (`pytorch-cpu`, 0.207 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`4x4,rhs=1`): `tenferro-trace` is 12.1x faster than the slowest successful cell (`pytorch-cpu`, 0.207 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`8x8,rhs=1`): `jax-cpu` is 21.1x faster than the slowest successful cell (`pytorch-cpu`, 0.159 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_vjp` (f64, threads=4, shape=`2x2,rhs=1`): `jax-cpu` is 12.7x faster than the slowest successful cell (`pytorch-cpu`, 0.106 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_jvp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 15.9x faster than the slowest successful cell (`tenferro-eager`, 0.142 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_jvp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 15.8x faster than the slowest successful cell (`tenferro-eager`, 0.177 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/qr` (f64, threads=4, shape=`2x2`): `tenferro-trace` is 13.7x faster than the slowest successful cell (`pytorch-cpu`, 0.043 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

### Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

No cell exceeded the conservative physical bound by more than 10x.
