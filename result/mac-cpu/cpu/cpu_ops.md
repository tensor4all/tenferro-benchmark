# CPU Benchmark Results

- Target profile: `mac-cpu`
- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`
- Benchmark commit: `1f535e1fbaf9c29d77b73435cefd6fab66887ddc`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/mac-cpu/cpu/einsum/20261220_172548/cpu_ops_report.md`.


- Suite: `cpu/cpu_ops`
- Target profile: `mac-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/mac-cpu/cpu/einsum/20261220_172548/run.yaml`
- Timestamp: `2026-12-20T17:25:48.963158+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one CPU ops run under `data/results/mac-cpu/cpu/einsum/20261220_172548`.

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


- CSV: `data/results/mac-cpu/cpu/einsum/20261220_172548/cpu_ops_t1_20261220_172548.csv`

### CPU Benchmark Items

Small rows use time/memory-bounded batches, normalized per operation. Tenferro eager/trace share a CPU execution scope outside timing. Eager primal and backward rows reuse a borrowed session entered before sampling. A backward row times the forward pass plus `EagerTensor::backward` run through that session's engine, one operation per sample; its gradients are checked against scalar references before timing, and accumulated gradients are cleared after every sample, outside timing. Raw JSONL records contain batch durations and operation counts.

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| batched | `batched_eigh` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.010 ± 0.001 | 0.007 ± 0.000 | 0.008 ± 0.000 | 0.019 ± 0.002 | - | - |
| batched | `batched_eigh` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.021 ± 0.002 | 0.021 ± 0.000 | 0.020 ± 0.002 | 0.043 ± 0.004 | - | - |
| batched | `batched_eigh` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.022 ± 0.002 | 0.023 ± 0.005 | 0.031 ± 0.014 | 0.047 ± 0.023 | - | - |
| batched | `batched_eigh` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.080 ± 0.002 | 0.091 ± 0.009 | 0.134 ± 0.061 | 0.107 ± 0.004 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.001 ± 0.000 | 0.002 ± 0.000 | 0.012 ± 0.013 | 0.089 ± 0.026 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.001 ± 0.000 | 0.002 ± 0.000 | 0.009 ± 0.001 | 0.108 ± 0.048 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `4x4xbatch1024 (native batch layout)` | - | 0.016 ± 0.002 | 0.013 ± 0.000 | 0.040 ± 0.005 | 0.116 ± 0.085 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.011 ± 0.005 | 0.091 ± 0.010 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.002 ± 0.000 | 0.003 ± 0.001 | 0.018 ± 0.009 | 0.114 ± 0.018 | - | - |
| batched | `batched_qr` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.007 ± 0.001 | 0.005 ± 0.001 | 0.010 ± 0.009 | 0.015 ± 0.003 | - | - |
| batched | `batched_qr` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.014 ± 0.000 | 0.011 ± 0.000 | 0.021 ± 0.007 | 0.028 ± 0.002 | - | - |
| batched | `batched_qr` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.008 ± 0.000 | 0.008 ± 0.001 | 0.012 ± 0.010 | 0.026 ± 0.010 | - | - |
| batched | `batched_qr` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.024 ± 0.001 | 0.024 ± 0.002 | 0.036 ± 0.006 | 0.046 ± 0.003 | - | - |
| batched | `batched_solve` | f64 | 1 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.015 ± 0.005 | 0.014 ± 0.005 | - | - |
| batched | `batched_solve` | f64 | 1 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.010 ± 0.000 | 0.007 ± 0.000 | 0.016 ± 0.010 | 0.015 ± 0.004 | - | - |
| batched | `batched_solve` | f64 | 1 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.006 ± 0.000 | 0.006 ± 0.001 | 0.015 ± 0.011 | 0.016 ± 0.010 | - | - |
| batched | `batched_solve` | f64 | 1 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.013 ± 0.002 | 0.012 ± 0.001 | 0.022 ± 0.002 | 0.024 ± 0.008 | - | - |
| batched | `batched_svd` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.013 ± 0.006 | 0.011 ± 0.001 | 0.031 ± 0.014 | 0.046 ± 0.004 | - | - |
| batched | `batched_svd` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.035 ± 0.000 | 0.035 ± 0.001 | 0.043 ± 0.007 | 0.148 ± 0.020 | - | - |
| batched | `batched_svd` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.035 ± 0.002 | 0.034 ± 0.002 | 0.080 ± 0.047 | 0.103 ± 0.043 | - | - |
| batched | `batched_svd` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.140 ± 0.008 | 0.144 ± 0.008 | 0.165 ± 0.011 | 0.243 ± 0.013 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.015 ± 0.000 | 0.005 ± 0.000 | 0.080 ± 0.016 | 0.010 ± 0.003 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.015 ± 0.000 | 0.006 ± 0.001 | 0.066 ± 0.011 | 0.007 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.020 ± 0.018 | 0.006 ± 0.003 | 0.070 ± 0.051 | 0.019 ± 0.011 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.018 ± 0.005 | 0.009 ± 0.001 | 0.069 ± 0.015 | 0.031 ± 0.004 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.026 ± 0.006 | 0.021 ± 0.004 | 0.063 ± 0.047 | 0.014 ± 0.004 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.029 ± 0.006 | 0.038 ± 0.003 | 0.069 ± 0.023 | 0.020 ± 0.005 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.026 ± 0.002 | 0.024 ± 0.000 | 0.077 ± 0.031 | 0.014 ± 0.010 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.036 ± 0.004 | 0.049 ± 0.008 | 0.065 ± 0.006 | 0.028 ± 0.004 | - | - |
| large | `eigh` | f64 | 1 | `64x64` | - | 0.318 ± 0.032 | 0.459 ± 0.135 | 0.312 ± 0.016 | 0.322 ± 0.037 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `256x256` | - | 14.915 ± 0.481 | 11.509 ± 5.624 | 8.356 ± 3.635 | 6.661 ± 0.541 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `512x512` | - | 80.178 ± 6.374 | 52.550 ± 0.464 | 36.948 ± 9.599 | 40.696 ± 8.159 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `256x256` | - | 8.583 ± 1.054 | 10.074 ± 1.659 | 7.381 ± 2.153 | 8.461 ± 2.618 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `512x512` | - | 45.216 ± 2.428 | 52.522 ± 1.147 | 34.435 ± 9.390 | 50.961 ± 8.498 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 1 | `256x256` | - | 9.886 ± 0.455 | 5.352 ± 0.094 | 3.429 ± 2.148 | 2.954 ± 0.126 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 1 | `512x512` | - | 70.626 ± 6.082 | 34.721 ± 0.608 | 27.668 ± 9.888 | 24.072 ± 3.849 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 1 | `256x256` | - | 9.072 ± 0.735 | 7.519 ± 3.401 | 2.655 ± 1.396 | 2.659 ± 0.196 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 1 | `512x512` | - | 70.411 ± 3.778 | 37.320 ± 9.502 | 12.338 ± 9.570 | 19.952 ± 2.294 | - | - |
| large | `grad_sum_matmul` | f64 | 1 | `64x64` | - | 0.020 ± 0.002 | 0.019 ± 0.000 | 0.011 ± 0.001 | 0.027 ± 0.014 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 1 | `64x64` | - | 0.063 ± 0.000 | 0.059 ± 0.017 | 0.049 ± 0.008 | 0.061 ± 0.013 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 1 | `256x256` | - | 14.050 ± 0.193 | 8.067 ± 0.149 | 3.407 ± 0.621 | 3.949 ± 0.042 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 1 | `512x512` | - | 99.763 ± 8.137 | 59.367 ± 3.559 | 20.802 ± 2.754 | 30.429 ± 0.499 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 1 | `256x256` | - | 11.700 ± 1.188 | 9.352 ± 1.542 | 3.506 ± 1.256 | 3.827 ± 0.009 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 1 | `512x512` | - | 79.192 ± 4.896 | 60.308 ± 7.533 | 16.428 ± 1.245 | 31.162 ± 1.530 | - | - |
| large | `grad_sum_solve_backward` | f64 | 1 | `64x64,rhs=1` | - | 0.042 ± 0.000 | 0.098 ± 0.015 | 0.129 ± 0.072 | 0.035 ± 0.005 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 1 | `256x256,rhs=1` | - | 1.053 ± 0.122 | 1.016 ± 0.241 | 0.531 ± 0.252 | 0.317 ± 0.012 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 1 | `512x512,rhs=1` | - | 6.954 ± 0.876 | 6.404 ± 1.083 | 3.331 ± 1.771 | 1.464 ± 0.117 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 1 | `256x256,rhs=1` | - | 0.554 ± 0.022 | 1.189 ± 0.503 | 1.541 ± 1.252 | 0.382 ± 0.035 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 1 | `512x512,rhs=1` | - | 3.635 ± 0.163 | 6.066 ± 0.181 | 3.752 ± 0.481 | 3.116 ± 0.892 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 1 | `64x64` | - | 0.486 ± 0.004 | 0.703 ± 0.197 | 0.600 ± 0.166 | 0.434 ± 0.017 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `256x256` | - | 25.018 ± 2.803 | 20.981 ± 3.088 | 11.499 ± 5.049 | 9.450 ± 0.255 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `512x512` | - | 189.097 ± 5.649 | 134.227 ± 4.843 | 84.561 ± 16.161 | 66.048 ± 2.969 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `256x256` | - | 12.712 ± 0.673 | 21.783 ± 1.001 | 10.878 ± 1.152 | 9.464 ± 0.087 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `512x512` | - | 86.136 ± 4.519 | 125.710 ± 3.227 | 72.122 ± 9.773 | 67.186 ± 11.202 | - | - |
| large | `matmul` | f64 | 1 | `128x128` | - | 0.133 ± 0.029 | 0.112 ± 0.037 | 0.030 ± 0.006 | 0.131 ± 0.034 | - | - |
| large | `matmul` | f64 | 1 | `256x256` | - | 0.815 ± 0.294 | 0.910 ± 0.720 | 0.191 ± 0.022 | 0.860 ± 0.076 | - | - |
| large | `matmul_rect` | f64 | 1 | `256x1024 * 1024x256` | - | 3.365 ± 0.238 | 3.911 ± 4.669 | 0.718 ± 0.035 | 3.457 ± 0.318 | - | - |
| large | `qr` | f64 | 1 | `64x64` | - | 0.067 ± 0.001 | 0.081 ± 0.033 | 0.073 ± 0.005 | 0.077 ± 0.005 | - | - |
| large | `solve` | f64 | 1 | `64x64,rhs=1` | - | 0.022 ± 0.001 | 0.020 ± 0.002 | 0.034 ± 0.005 | 0.029 ± 0.004 | - | - |
| large | `solve` | f64 | 1 | `64x64,rhs=16` | - | 0.028 ± 0.000 | 0.024 ± 0.001 | 0.044 ± 0.006 | 0.037 ± 0.004 | - | - |
| large | `solve` | f64 | 1 | `64x64,rhs=64` | - | 0.055 ± 0.000 | 0.040 ± 0.001 | 0.075 ± 0.027 | 0.100 ± 0.075 | - | - |
| large | `svd` | f64 | 1 | `64x64` | - | 0.485 ± 0.021 | 0.696 ± 0.315 | 0.412 ± 0.012 | 0.436 ± 0.020 | - | - |
| small | `eigh` | f64 | 1 | `2x2` | - | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.004 ± 0.001 | 0.008 ± 0.001 | - | - |
| small | `eigh` | f64 | 1 | `4x4` | - | 0.004 ± 0.000 | 0.003 ± 0.000 | 0.006 ± 0.001 | 0.009 ± 0.002 | - | - |
| small | `eigh` | f64 | 1 | `8x8` | - | 0.007 ± 0.000 | 0.006 ± 0.000 | 0.009 ± 0.003 | 0.012 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 1 | `2x2` | - | 0.001 ± 0.000 | 0.004 ± 0.001 | 0.007 ± 0.000 | 0.116 ± 0.031 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 1 | `4x4` | - | 0.001 ± 0.000 | 0.004 ± 0.000 | 0.008 ± 0.001 | 0.078 ± 0.021 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 1 | `8x8` | - | 0.001 ± 0.000 | 0.004 ± 0.000 | 0.009 ± 0.001 | 0.080 ± 0.002 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `2x2` | - | 0.026 ± 0.001 | 0.016 ± 0.001 | 0.075 ± 0.008 | 0.006 ± 0.001 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `4x4` | - | 0.032 ± 0.001 | 0.019 ± 0.002 | 0.073 ± 0.020 | 0.008 ± 0.001 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `8x8` | - | 0.057 ± 0.008 | 0.028 ± 0.003 | 0.085 ± 0.004 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `2x2` | - | 0.022 ± 0.001 | 0.015 ± 0.001 | 0.058 ± 0.003 | 0.007 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `4x4` | - | 0.025 ± 0.000 | 0.015 ± 0.000 | 0.061 ± 0.002 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `8x8` | - | 0.026 ± 0.002 | 0.027 ± 0.008 | 0.073 ± 0.008 | 0.009 ± 0.001 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 1 | `2x2` | - | 0.061 ± 0.006 | 0.015 ± 0.000 | 0.118 ± 0.041 | 0.010 ± 0.004 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 1 | `4x4` | - | 0.065 ± 0.003 | 0.017 ± 0.002 | 0.101 ± 0.003 | 0.007 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 1 | `8x8` | - | 0.079 ± 0.014 | 0.019 ± 0.001 | 0.107 ± 0.004 | 0.006 ± 0.001 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 1 | `2x2` | - | 0.046 ± 0.001 | 0.017 ± 0.001 | 0.097 ± 0.016 | 0.008 ± 0.001 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 1 | `4x4` | - | 0.050 ± 0.005 | 0.017 ± 0.001 | 0.083 ± 0.004 | 0.007 ± 0.001 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 1 | `8x8` | - | 0.049 ± 0.003 | 0.020 ± 0.005 | 0.090 ± 0.005 | 0.007 ± 0.002 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 1 | `2x2` | - | 0.021 ± 0.005 | 0.005 ± 0.000 | 0.025 ± 0.031 | 0.008 ± 0.002 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 1 | `4x4` | - | 0.014 ± 0.000 | 0.006 ± 0.000 | 0.024 ± 0.004 | 0.007 ± 0.000 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 1 | `8x8` | - | 0.014 ± 0.000 | 0.006 ± 0.004 | 0.032 ± 0.004 | 0.006 ± 0.001 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 1 | `2x2` | - | 0.063 ± 0.008 | 0.022 ± 0.000 | 0.081 ± 0.011 | 0.009 ± 0.001 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 1 | `4x4` | - | 0.053 ± 0.001 | 0.023 ± 0.000 | 0.076 ± 0.005 | 0.007 ± 0.001 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 1 | `8x8` | - | 0.054 ± 0.001 | 0.039 ± 0.015 | 0.089 ± 0.014 | 0.005 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 1 | `2x2` | - | 0.054 ± 0.003 | 0.023 ± 0.000 | 0.077 ± 0.009 | 0.007 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 1 | `4x4` | - | 0.054 ± 0.008 | 0.027 ± 0.001 | 0.077 ± 0.007 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 1 | `8x8` | - | 0.059 ± 0.061 | 0.031 ± 0.007 | 0.090 ± 0.004 | 0.005 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 1 | `2x2,rhs=1` | - | 0.022 ± 0.001 | 0.015 ± 0.003 | 0.048 ± 0.028 | 0.009 ± 0.001 | - | - |
| small | `grad_sum_solve_backward` | f64 | 1 | `4x4,rhs=1` | - | 0.024 ± 0.004 | 0.015 ± 0.001 | 0.048 ± 0.028 | 0.010 ± 0.001 | - | - |
| small | `grad_sum_solve_backward` | f64 | 1 | `8x8,rhs=1` | - | 0.022 ± 0.001 | 0.024 ± 0.006 | 0.040 ± 0.002 | 0.012 ± 0.003 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 1 | `2x2,rhs=1` | - | 0.026 ± 0.014 | 0.010 ± 0.001 | 0.160 ± 0.018 | 0.009 ± 0.002 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 1 | `4x4,rhs=1` | - | 0.025 ± 0.000 | 0.010 ± 0.000 | 0.169 ± 0.017 | 0.007 ± 0.001 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 1 | `8x8,rhs=1` | - | 0.024 ± 0.000 | 0.012 ± 0.003 | 0.176 ± 0.044 | 0.009 ± 0.001 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 1 | `2x2,rhs=1` | - | 0.026 ± 0.002 | 0.010 ± 0.000 | 0.077 ± 0.005 | 0.009 ± 0.001 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 1 | `4x4,rhs=1` | - | 0.025 ± 0.001 | 0.011 ± 0.001 | 0.074 ± 0.008 | 0.007 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 1 | `8x8,rhs=1` | - | 0.024 ± 0.002 | 0.014 ± 0.003 | 0.076 ± 0.002 | 0.010 ± 0.003 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 1 | `2x2` | - | 0.022 ± 0.008 | 0.010 ± 0.001 | 0.043 ± 0.018 | 0.012 ± 0.001 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 1 | `4x4` | - | 0.021 ± 0.001 | 0.013 ± 0.000 | 0.041 ± 0.013 | 0.012 ± 0.001 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 1 | `8x8` | - | 0.028 ± 0.002 | 0.032 ± 0.011 | 0.042 ± 0.002 | 0.021 ± 0.003 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `2x2` | - | 0.025 ± 0.000 | 0.010 ± 0.000 | 0.118 ± 0.097 | 0.009 ± 0.001 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `4x4` | - | 0.032 ± 0.014 | 0.015 ± 0.001 | 0.100 ± 0.108 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `8x8` | - | 0.041 ± 0.005 | 0.034 ± 0.008 | 0.122 ± 0.048 | 0.020 ± 0.003 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `2x2` | - | 0.020 ± 0.002 | 0.010 ± 0.001 | 0.063 ± 0.010 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `4x4` | - | 0.025 ± 0.010 | 0.013 ± 0.000 | 0.065 ± 0.082 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `8x8` | - | 0.030 ± 0.004 | 0.022 ± 0.011 | 0.074 ± 0.011 | 0.019 ± 0.004 | - | - |
| small | `matmul` | f64 | 1 | `2x2` | - | 0.001 ± 0.000 | 0.002 ± 0.000 | 0.001 ± 0.000 | 0.006 ± 0.003 | - | - |
| small | `matmul` | f64 | 1 | `32x32` | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.002 ± 0.001 | 0.010 ± 0.016 | - | - |
| small | `matmul` | f64 | 1 | `4x4` | - | 0.001 ± 0.000 | 0.002 ± 0.000 | 0.001 ± 0.000 | 0.007 ± 0.002 | - | - |
| small | `matmul` | f64 | 1 | `64x64` | - | 0.016 ± 0.000 | 0.017 ± 0.001 | 0.007 ± 0.000 | 0.028 ± 0.012 | - | - |
| small | `matmul` | f64 | 1 | `8x8` | - | 0.001 ± 0.000 | 0.002 ± 0.000 | 0.001 ± 0.000 | 0.005 ± 0.000 | - | - |
| small | `qr` | f64 | 1 | `2x2` | - | 0.003 ± 0.001 | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.009 ± 0.002 | - | - |
| small | `qr` | f64 | 1 | `4x4` | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.007 ± 0.001 | - | - |
| small | `qr` | f64 | 1 | `8x8` | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.004 ± 0.001 | 0.008 ± 0.001 | - | - |
| small | `solve` | f64 | 1 | `2x2,rhs=1` | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.008 ± 0.001 | 0.007 ± 0.001 | - | - |
| small | `solve` | f64 | 1 | `2x2,rhs=4` | - | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.008 ± 0.001 | 0.007 ± 0.002 | - | - |
| small | `solve` | f64 | 1 | `4x4,rhs=1` | - | 0.003 ± 0.001 | 0.003 ± 0.000 | 0.009 ± 0.002 | 0.006 ± 0.001 | - | - |
| small | `solve` | f64 | 1 | `4x4,rhs=4` | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.009 ± 0.001 | 0.006 ± 0.001 | - | - |
| small | `solve` | f64 | 1 | `8x8,rhs=1` | - | 0.004 ± 0.001 | 0.003 ± 0.001 | 0.010 ± 0.002 | 0.006 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `8x8,rhs=4` | - | 0.003 ± 0.000 | 0.004 ± 0.002 | 0.009 ± 0.002 | 0.006 ± 0.001 | - | - |
| small | `svd` | f64 | 1 | `2x2` | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.005 ± 0.001 | 0.014 ± 0.008 | - | - |
| small | `svd` | f64 | 1 | `4x4` | - | 0.006 ± 0.001 | 0.004 ± 0.000 | 0.009 ± 0.001 | 0.016 ± 0.002 | - | - |
| small | `svd` | f64 | 1 | `8x8` | - | 0.011 ± 0.001 | 0.010 ± 0.000 | 0.015 ± 0.005 | 0.018 ± 0.002 | - | - |

### Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch16 (native batch layout)`): `tenferro-eager` is 65.7x faster than the slowest successful cell (`jax-cpu`, 0.089 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch16 (native batch layout)`): `tenferro-trace` is 39.0x faster than the slowest successful cell (`jax-cpu`, 0.089 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch64 (native batch layout)`): `pytorch-cpu` is 12.7x faster than the slowest successful cell (`jax-cpu`, 0.108 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch64 (native batch layout)`): `tenferro-eager` is 73.2x faster than the slowest successful cell (`jax-cpu`, 0.108 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch64 (native batch layout)`): `tenferro-trace` is 56.3x faster than the slowest successful cell (`jax-cpu`, 0.108 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch16 (native batch layout)`): `tenferro-eager` is 51.8x faster than the slowest successful cell (`jax-cpu`, 0.091 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch16 (native batch layout)`): `tenferro-trace` is 38.6x faster than the slowest successful cell (`jax-cpu`, 0.091 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch64 (native batch layout)`): `tenferro-eager` is 58.5x faster than the slowest successful cell (`jax-cpu`, 0.114 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch64 (native batch layout)`): `tenferro-trace` is 39.4x faster than the slowest successful cell (`jax-cpu`, 0.114 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=1, shape=`2x2xbatch16 (native batch layout)`): `tenferro-trace` is 14.6x faster than the slowest successful cell (`pytorch-cpu`, 0.080 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=1, shape=`2x2xbatch64 (native batch layout)`): `tenferro-trace` is 10.3x faster than the slowest successful cell (`pytorch-cpu`, 0.066 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=1, shape=`4x4xbatch16 (native batch layout)`): `tenferro-trace` is 11.3x faster than the slowest successful cell (`pytorch-cpu`, 0.070 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`2x2`): `pytorch-cpu` is 15.5x faster than the slowest successful cell (`jax-cpu`, 0.116 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`2x2`): `tenferro-eager` is 86.2x faster than the slowest successful cell (`jax-cpu`, 0.116 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`2x2`): `tenferro-trace` is 28.2x faster than the slowest successful cell (`jax-cpu`, 0.116 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`4x4`): `tenferro-eager` is 62.4x faster than the slowest successful cell (`jax-cpu`, 0.078 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`4x4`): `tenferro-trace` is 17.8x faster than the slowest successful cell (`jax-cpu`, 0.078 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`8x8`): `tenferro-eager` is 58.0x faster than the slowest successful cell (`jax-cpu`, 0.080 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`8x8`): `tenferro-trace` is 20.1x faster than the slowest successful cell (`jax-cpu`, 0.080 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_eigh_jvp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 11.9x faster than the slowest successful cell (`pytorch-cpu`, 0.075 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_eigh_jvp` (f64, threads=1, shape=`8x8`): `jax-cpu` is 10.0x faster than the slowest successful cell (`pytorch-cpu`, 0.085 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 12.4x faster than the slowest successful cell (`pytorch-cpu`, 0.118 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=1, shape=`4x4`): `jax-cpu` is 15.2x faster than the slowest successful cell (`pytorch-cpu`, 0.101 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=1, shape=`8x8`): `jax-cpu` is 18.7x faster than the slowest successful cell (`pytorch-cpu`, 0.107 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 12.4x faster than the slowest successful cell (`pytorch-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=1, shape=`4x4`): `jax-cpu` is 11.7x faster than the slowest successful cell (`pytorch-cpu`, 0.083 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=1, shape=`8x8`): `jax-cpu` is 12.4x faster than the slowest successful cell (`pytorch-cpu`, 0.090 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=1, shape=`4x4`): `jax-cpu` is 10.1x faster than the slowest successful cell (`pytorch-cpu`, 0.076 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=1, shape=`8x8`): `jax-cpu` is 16.9x faster than the slowest successful cell (`pytorch-cpu`, 0.089 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 10.6x faster than the slowest successful cell (`pytorch-cpu`, 0.077 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=1, shape=`8x8`): `jax-cpu` is 17.8x faster than the slowest successful cell (`pytorch-cpu`, 0.090 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`2x2,rhs=1`): `jax-cpu` is 17.8x faster than the slowest successful cell (`pytorch-cpu`, 0.160 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`2x2,rhs=1`): `tenferro-trace` is 16.3x faster than the slowest successful cell (`pytorch-cpu`, 0.160 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`4x4,rhs=1`): `jax-cpu` is 23.8x faster than the slowest successful cell (`pytorch-cpu`, 0.169 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`4x4,rhs=1`): `tenferro-trace` is 17.1x faster than the slowest successful cell (`pytorch-cpu`, 0.169 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`8x8,rhs=1`): `jax-cpu` is 19.0x faster than the slowest successful cell (`pytorch-cpu`, 0.176 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`8x8,rhs=1`): `tenferro-trace` is 15.3x faster than the slowest successful cell (`pytorch-cpu`, 0.176 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_vjp` (f64, threads=1, shape=`4x4,rhs=1`): `jax-cpu` is 10.9x faster than the slowest successful cell (`pytorch-cpu`, 0.074 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_jvp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 12.9x faster than the slowest successful cell (`pytorch-cpu`, 0.118 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_jvp` (f64, threads=1, shape=`2x2`): `tenferro-trace` is 12.2x faster than the slowest successful cell (`pytorch-cpu`, 0.118 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

### Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

No cell exceeded the conservative physical bound by more than 10x.

## Threads: 4

Source report: `data/results/mac-cpu/cpu/einsum/20261220_175925/cpu_ops_report.md`.


- Suite: `cpu/cpu_ops`
- Target profile: `mac-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/mac-cpu/cpu/einsum/20261220_175925/run.yaml`
- Timestamp: `2026-12-20T17:59:25.128825+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one CPU ops run under `data/results/mac-cpu/cpu/einsum/20261220_175925`.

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


- CSV: `data/results/mac-cpu/cpu/einsum/20261220_175925/cpu_ops_t4_20261220_175925.csv`

### CPU Benchmark Items

Small rows use time/memory-bounded batches, normalized per operation. Tenferro eager/trace share a CPU execution scope outside timing. Eager primal and backward rows reuse a borrowed session entered before sampling. A backward row times the forward pass plus `EagerTensor::backward` run through that session's engine, one operation per sample; its gradients are checked against scalar references before timing, and accumulated gradients are cleared after every sample, outside timing. Raw JSONL records contain batch durations and operation counts.

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| batched | `batched_eigh` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.008 ± 0.000 | 0.007 ± 0.000 | 0.008 ± 0.001 | 0.018 ± 0.006 | - | - |
| batched | `batched_eigh` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.020 ± 0.001 | 0.021 ± 0.001 | 0.020 ± 0.002 | 0.056 ± 0.026 | - | - |
| batched | `batched_eigh` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.021 ± 0.001 | 0.035 ± 0.004 | 0.027 ± 0.003 | 0.029 ± 0.005 | - | - |
| batched | `batched_eigh` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.081 ± 0.004 | 0.109 ± 0.015 | 0.081 ± 0.010 | 0.126 ± 0.040 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.001 ± 0.000 | 0.002 ± 0.000 | 0.007 ± 0.001 | 0.083 ± 0.016 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.002 ± 0.000 | 0.002 ± 0.001 | 0.008 ± 0.000 | 0.090 ± 0.019 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `4x4xbatch1024 (native batch layout)` | - | 0.014 ± 0.000 | 0.013 ± 0.000 | 0.068 ± 0.016 | 0.227 ± 0.032 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.002 ± 0.000 | 0.003 ± 0.001 | 0.008 ± 0.002 | 0.096 ± 0.007 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.010 ± 0.001 | 0.090 ± 0.017 | - | - |
| batched | `batched_qr` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.006 ± 0.000 | 0.004 ± 0.000 | 0.033 ± 0.028 | 0.016 ± 0.003 | - | - |
| batched | `batched_qr` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.013 ± 0.002 | 0.015 ± 0.001 | 0.050 ± 0.022 | 0.028 ± 0.004 | - | - |
| batched | `batched_qr` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.008 ± 0.001 | 0.013 ± 0.004 | 0.040 ± 0.027 | 0.019 ± 0.003 | - | - |
| batched | `batched_qr` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.025 ± 0.002 | 0.035 ± 0.001 | 0.073 ± 0.015 | 0.072 ± 0.026 | - | - |
| batched | `batched_solve` | f64 | 4 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.005 ± 0.000 | 0.005 ± 0.000 | 0.056 ± 0.033 | 0.011 ± 0.005 | - | - |
| batched | `batched_solve` | f64 | 4 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.009 ± 0.001 | 0.008 ± 0.002 | 0.050 ± 0.008 | 0.013 ± 0.006 | - | - |
| batched | `batched_solve` | f64 | 4 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.006 ± 0.000 | 0.005 ± 0.001 | 0.051 ± 0.031 | 0.010 ± 0.001 | - | - |
| batched | `batched_solve` | f64 | 4 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.013 ± 0.000 | 0.015 ± 0.001 | 0.055 ± 0.008 | 0.023 ± 0.003 | - | - |
| batched | `batched_svd` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.013 ± 0.001 | 0.012 ± 0.008 | 0.015 ± 0.003 | 0.048 ± 0.005 | - | - |
| batched | `batched_svd` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.033 ± 0.007 | 0.049 ± 0.009 | 0.044 ± 0.014 | 0.135 ± 0.014 | - | - |
| batched | `batched_svd` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.035 ± 0.001 | 0.033 ± 0.009 | 0.041 ± 0.007 | 0.081 ± 0.009 | - | - |
| batched | `batched_svd` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.137 ± 0.002 | 0.189 ± 0.035 | 0.183 ± 0.055 | 0.316 ± 0.045 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.015 ± 0.000 | 0.007 ± 0.002 | 0.053 ± 0.006 | 0.010 ± 0.011 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.016 ± 0.001 | 0.008 ± 0.005 | 0.055 ± 0.010 | 0.009 ± 0.003 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.016 ± 0.000 | 0.007 ± 0.002 | 0.073 ± 0.024 | 0.012 ± 0.016 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.019 ± 0.002 | 0.011 ± 0.002 | 0.076 ± 0.025 | 0.073 ± 0.032 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.025 ± 0.001 | 0.029 ± 0.003 | 0.064 ± 0.025 | 0.014 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.029 ± 0.001 | 0.041 ± 0.001 | 0.103 ± 0.019 | 0.018 ± 0.015 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.026 ± 0.004 | 0.045 ± 0.015 | 0.103 ± 0.039 | 0.017 ± 0.014 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.035 ± 0.001 | 0.050 ± 0.008 | 0.115 ± 0.018 | 0.061 ± 0.028 | - | - |
| large | `eigh` | f64 | 4 | `64x64` | - | 0.338 ± 0.052 | 0.369 ± 0.074 | 0.296 ± 0.010 | 0.413 ± 0.046 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `256x256` | - | 16.223 ± 0.576 | 10.266 ± 0.640 | 4.616 ± 0.642 | 7.673 ± 2.390 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `512x512` | - | 76.738 ± 6.551 | 52.922 ± 1.892 | 32.821 ± 2.091 | 42.557 ± 6.919 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `256x256` | - | 7.739 ± 1.013 | 10.674 ± 5.568 | 6.038 ± 0.357 | 6.939 ± 2.389 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `512x512` | - | 39.463 ± 1.730 | 50.027 ± 8.505 | 30.433 ± 4.778 | 40.018 ± 3.496 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 4 | `256x256` | - | 6.187 ± 2.638 | 3.879 ± 0.520 | 2.223 ± 0.559 | 3.775 ± 1.756 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 4 | `512x512` | - | 41.506 ± 6.505 | 23.133 ± 7.551 | 24.438 ± 7.461 | 14.050 ± 1.272 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 4 | `256x256` | - | 6.621 ± 0.105 | 6.907 ± 2.302 | 1.676 ± 1.043 | 4.737 ± 1.670 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 4 | `512x512` | - | 39.243 ± 5.029 | 23.445 ± 6.120 | 12.584 ± 2.385 | 14.370 ± 3.389 | - | - |
| large | `grad_sum_matmul` | f64 | 4 | `64x64` | - | 0.036 ± 0.005 | 0.040 ± 0.007 | 0.011 ± 0.002 | 0.043 ± 0.012 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 4 | `64x64` | - | 0.105 ± 0.006 | 0.066 ± 0.008 | 0.044 ± 0.006 | 0.117 ± 0.039 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 4 | `256x256` | - | 9.164 ± 1.601 | 9.245 ± 1.759 | 2.997 ± 1.154 | 5.826 ± 4.123 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 4 | `512x512` | - | 78.324 ± 24.837 | 42.938 ± 4.036 | 16.795 ± 0.586 | 23.741 ± 2.786 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 4 | `256x256` | - | 8.835 ± 1.224 | 7.982 ± 1.303 | 3.282 ± 0.595 | 5.568 ± 2.172 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 4 | `512x512` | - | 64.205 ± 8.921 | 42.538 ± 6.549 | 16.449 ± 0.958 | 24.632 ± 3.087 | - | - |
| large | `grad_sum_solve_backward` | f64 | 4 | `64x64,rhs=1` | - | 0.060 ± 0.028 | 0.083 ± 0.008 | 0.075 ± 0.014 | 0.084 ± 0.018 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 4 | `256x256,rhs=1` | - | 1.250 ± 0.169 | 1.480 ± 0.591 | 0.583 ± 0.123 | 0.504 ± 0.187 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 4 | `512x512,rhs=1` | - | 6.469 ± 2.006 | 4.579 ± 0.454 | 1.990 ± 0.494 | 2.333 ± 0.254 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 4 | `256x256,rhs=1` | - | 0.493 ± 0.030 | 1.285 ± 0.654 | 0.588 ± 0.048 | 0.791 ± 0.211 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 4 | `512x512,rhs=1` | - | 2.541 ± 0.200 | 4.286 ± 0.377 | 4.596 ± 0.501 | 1.894 ± 0.098 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 4 | `64x64` | - | 0.662 ± 0.074 | 0.971 ± 0.148 | 0.500 ± 0.108 | 0.565 ± 0.058 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `256x256` | - | 22.108 ± 1.113 | 22.924 ± 6.525 | 10.283 ± 2.061 | 12.070 ± 1.751 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `512x512` | - | 144.392 ± 9.203 | 137.746 ± 9.243 | 56.205 ± 4.383 | 73.544 ± 7.457 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `256x256` | - | 11.555 ± 1.226 | 24.755 ± 3.434 | 8.659 ± 1.732 | 12.736 ± 5.309 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `512x512` | - | 79.991 ± 9.649 | 123.823 ± 3.308 | 53.465 ± 10.634 | 76.676 ± 8.138 | - | - |
| large | `matmul` | f64 | 4 | `128x128` | - | 0.090 ± 0.018 | 0.111 ± 0.020 | 0.029 ± 0.004 | 0.188 ± 0.021 | - | - |
| large | `matmul` | f64 | 4 | `256x256` | - | 0.512 ± 0.038 | 0.487 ± 0.011 | 0.211 ± 0.032 | 0.735 ± 0.100 | - | - |
| large | `matmul_rect` | f64 | 4 | `256x1024 * 1024x256` | - | 1.720 ± 0.113 | 1.972 ± 0.527 | 0.716 ± 0.177 | 2.689 ± 1.040 | - | - |
| large | `qr` | f64 | 4 | `64x64` | - | 0.064 ± 0.004 | 0.072 ± 0.002 | 0.111 ± 0.027 | 0.117 ± 0.079 | - | - |
| large | `solve` | f64 | 4 | `64x64,rhs=1` | - | 0.025 ± 0.002 | 0.019 ± 0.000 | 0.034 ± 0.003 | 0.062 ± 0.008 | - | - |
| large | `solve` | f64 | 4 | `64x64,rhs=16` | - | 0.034 ± 0.003 | 0.024 ± 0.001 | 0.050 ± 0.028 | 0.107 ± 0.029 | - | - |
| large | `solve` | f64 | 4 | `64x64,rhs=64` | - | 0.066 ± 0.003 | 0.041 ± 0.006 | 0.067 ± 0.017 | 0.256 ± 0.105 | - | - |
| large | `svd` | f64 | 4 | `64x64` | - | 0.495 ± 0.021 | 0.531 ± 0.082 | 0.435 ± 0.061 | 0.595 ± 0.198 | - | - |
| small | `eigh` | f64 | 4 | `2x2` | - | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.007 ± 0.002 | - | - |
| small | `eigh` | f64 | 4 | `4x4` | - | 0.004 ± 0.001 | 0.003 ± 0.000 | 0.007 ± 0.007 | 0.009 ± 0.001 | - | - |
| small | `eigh` | f64 | 4 | `8x8` | - | 0.007 ± 0.000 | 0.007 ± 0.000 | 0.010 ± 0.001 | 0.013 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 4 | `2x2` | - | 0.002 ± 0.000 | 0.004 ± 0.000 | 0.007 ± 0.001 | 0.153 ± 0.118 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 4 | `4x4` | - | 0.002 ± 0.000 | 0.004 ± 0.000 | 0.008 ± 0.001 | 0.064 ± 0.012 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 4 | `8x8` | - | 0.002 ± 0.000 | 0.004 ± 0.002 | 0.010 ± 0.002 | 0.093 ± 0.015 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `2x2` | - | 0.031 ± 0.007 | 0.016 ± 0.000 | 0.068 ± 0.008 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `4x4` | - | 0.034 ± 0.002 | 0.018 ± 0.003 | 0.223 ± 0.104 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `8x8` | - | 0.037 ± 0.004 | 0.022 ± 0.007 | 0.088 ± 0.008 | 0.021 ± 0.006 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `2x2` | - | 0.026 ± 0.007 | 0.015 ± 0.003 | 0.054 ± 0.003 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `4x4` | - | 0.031 ± 0.003 | 0.016 ± 0.000 | 0.082 ± 0.164 | 0.010 ± 0.001 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `8x8` | - | 0.029 ± 0.004 | 0.031 ± 0.005 | 0.063 ± 0.004 | 0.020 ± 0.007 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 4 | `2x2` | - | 0.064 ± 0.002 | 0.027 ± 0.015 | 0.290 ± 0.035 | 0.009 ± 0.002 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 4 | `4x4` | - | 0.075 ± 0.038 | 0.017 ± 0.001 | 0.276 ± 0.076 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 4 | `8x8` | - | 0.056 ± 0.001 | 0.023 ± 0.006 | 0.409 ± 0.171 | 0.010 ± 0.006 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 4 | `2x2` | - | 0.055 ± 0.006 | 0.021 ± 0.006 | 0.197 ± 0.005 | 0.007 ± 0.001 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 4 | `4x4` | - | 0.072 ± 0.020 | 0.019 ± 0.002 | 0.177 ± 0.011 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 4 | `8x8` | - | 0.055 ± 0.005 | 0.019 ± 0.003 | 0.305 ± 0.064 | 0.011 ± 0.005 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 4 | `2x2` | - | 0.016 ± 0.007 | 0.006 ± 0.001 | 0.022 ± 0.001 | 0.007 ± 0.002 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 4 | `4x4` | - | 0.014 ± 0.000 | 0.006 ± 0.000 | 0.041 ± 0.022 | 0.008 ± 0.001 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 4 | `8x8` | - | 0.015 ± 0.002 | 0.008 ± 0.001 | 0.027 ± 0.003 | 0.013 ± 0.008 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 4 | `2x2` | - | 0.058 ± 0.003 | 0.023 ± 0.001 | 0.105 ± 0.001 | 0.007 ± 0.002 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 4 | `4x4` | - | 0.069 ± 0.035 | 0.025 ± 0.001 | 0.176 ± 0.064 | 0.009 ± 0.001 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 4 | `8x8` | - | 0.056 ± 0.021 | 0.030 ± 0.002 | 0.196 ± 0.038 | 0.015 ± 0.003 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 4 | `2x2` | - | 0.067 ± 0.015 | 0.025 ± 0.006 | 0.117 ± 0.006 | 0.007 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 4 | `4x4` | - | 0.067 ± 0.006 | 0.025 ± 0.001 | 0.191 ± 0.093 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 4 | `8x8` | - | 0.063 ± 0.004 | 0.026 ± 0.002 | 0.224 ± 0.056 | 0.016 ± 0.003 | - | - |
| small | `grad_sum_solve_backward` | f64 | 4 | `2x2,rhs=1` | - | 0.025 ± 0.004 | 0.015 ± 0.000 | 0.036 ± 0.002 | 0.008 ± 0.001 | - | - |
| small | `grad_sum_solve_backward` | f64 | 4 | `4x4,rhs=1` | - | 0.021 ± 0.000 | 0.016 ± 0.001 | 0.063 ± 0.046 | 0.009 ± 0.001 | - | - |
| small | `grad_sum_solve_backward` | f64 | 4 | `8x8,rhs=1` | - | 0.022 ± 0.000 | 0.019 ± 0.001 | 0.045 ± 0.001 | 0.013 ± 0.002 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 4 | `2x2,rhs=1` | - | 0.026 ± 0.001 | 0.011 ± 0.002 | 0.142 ± 0.007 | 0.009 ± 0.002 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 4 | `4x4,rhs=1` | - | 0.031 ± 0.001 | 0.011 ± 0.001 | 0.155 ± 0.022 | 0.006 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 4 | `8x8,rhs=1` | - | 0.026 ± 0.000 | 0.012 ± 0.002 | 0.203 ± 0.017 | 0.012 ± 0.006 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 4 | `2x2,rhs=1` | - | 0.030 ± 0.013 | 0.012 ± 0.002 | 0.074 ± 0.010 | 0.008 ± 0.002 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 4 | `4x4,rhs=1` | - | 0.027 ± 0.007 | 0.011 ± 0.000 | 0.074 ± 0.011 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 4 | `8x8,rhs=1` | - | 0.027 ± 0.001 | 0.012 ± 0.000 | 0.099 ± 0.014 | 0.010 ± 0.002 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 4 | `2x2` | - | 0.022 ± 0.001 | 0.010 ± 0.001 | 0.037 ± 0.005 | 0.009 ± 0.001 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 4 | `4x4` | - | 0.022 ± 0.001 | 0.027 ± 0.004 | 0.050 ± 0.028 | 0.012 ± 0.001 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 4 | `8x8` | - | 0.028 ± 0.001 | 0.025 ± 0.004 | 0.051 ± 0.009 | 0.031 ± 0.021 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `2x2` | - | 0.037 ± 0.018 | 0.011 ± 0.002 | 0.086 ± 0.004 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `4x4` | - | 0.032 ± 0.004 | 0.014 ± 0.001 | 0.134 ± 0.072 | 0.013 ± 0.001 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `8x8` | - | 0.037 ± 0.003 | 0.023 ± 0.001 | 0.126 ± 0.032 | 0.036 ± 0.011 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `2x2` | - | 0.024 ± 0.001 | 0.011 ± 0.003 | 0.061 ± 0.012 | 0.009 ± 0.001 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `4x4` | - | 0.025 ± 0.003 | 0.014 ± 0.001 | 0.096 ± 0.038 | 0.011 ± 0.001 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `8x8` | - | 0.026 ± 0.002 | 0.022 ± 0.001 | 0.077 ± 0.015 | 0.047 ± 0.009 | - | - |
| small | `matmul` | f64 | 4 | `2x2` | - | 0.001 ± 0.000 | 0.002 ± 0.000 | 0.001 ± 0.000 | 0.009 ± 0.013 | - | - |
| small | `matmul` | f64 | 4 | `32x32` | - | 0.006 ± 0.001 | 0.004 ± 0.000 | 0.003 ± 0.001 | 0.015 ± 0.009 | - | - |
| small | `matmul` | f64 | 4 | `4x4` | - | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.001 ± 0.000 | 0.007 ± 0.001 | - | - |
| small | `matmul` | f64 | 4 | `64x64` | - | 0.034 ± 0.008 | 0.015 ± 0.000 | 0.007 ± 0.001 | 0.045 ± 0.021 | - | - |
| small | `matmul` | f64 | 4 | `8x8` | - | 0.001 ± 0.000 | 0.002 ± 0.000 | 0.001 ± 0.001 | 0.005 ± 0.000 | - | - |
| small | `qr` | f64 | 4 | `2x2` | - | 0.005 ± 0.001 | 0.002 ± 0.003 | 0.021 ± 0.005 | 0.007 ± 0.001 | - | - |
| small | `qr` | f64 | 4 | `4x4` | - | 0.004 ± 0.001 | 0.003 ± 0.000 | 0.032 ± 0.012 | 0.006 ± 0.001 | - | - |
| small | `qr` | f64 | 4 | `8x8` | - | 0.004 ± 0.000 | 0.003 ± 0.000 | 0.021 ± 0.013 | 0.009 ± 0.001 | - | - |
| small | `solve` | f64 | 4 | `2x2,rhs=1` | - | 0.003 ± 0.000 | 0.003 ± 0.001 | 0.008 ± 0.002 | 0.006 ± 0.003 | - | - |
| small | `solve` | f64 | 4 | `2x2,rhs=4` | - | 0.004 ± 0.001 | 0.003 ± 0.001 | 0.008 ± 0.000 | 0.006 ± 0.001 | - | - |
| small | `solve` | f64 | 4 | `4x4,rhs=1` | - | 0.004 ± 0.000 | 0.003 ± 0.000 | 0.012 ± 0.006 | 0.007 ± 0.003 | - | - |
| small | `solve` | f64 | 4 | `4x4,rhs=4` | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.013 ± 0.009 | 0.014 ± 0.009 | - | - |
| small | `solve` | f64 | 4 | `8x8,rhs=1` | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.008 ± 0.002 | 0.006 ± 0.001 | - | - |
| small | `solve` | f64 | 4 | `8x8,rhs=4` | - | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.009 ± 0.003 | 0.008 ± 0.002 | - | - |
| small | `svd` | f64 | 4 | `2x2` | - | 0.004 ± 0.000 | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.012 ± 0.001 | - | - |
| small | `svd` | f64 | 4 | `4x4` | - | 0.007 ± 0.003 | 0.005 ± 0.001 | 0.009 ± 0.001 | 0.012 ± 0.004 | - | - |
| small | `svd` | f64 | 4 | `8x8` | - | 0.009 ± 0.000 | 0.009 ± 0.000 | 0.015 ± 0.002 | 0.022 ± 0.002 | - | - |

### Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch16 (native batch layout)`): `pytorch-cpu` is 11.2x faster than the slowest successful cell (`jax-cpu`, 0.083 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch16 (native batch layout)`): `tenferro-eager` is 57.8x faster than the slowest successful cell (`jax-cpu`, 0.083 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch16 (native batch layout)`): `tenferro-trace` is 46.1x faster than the slowest successful cell (`jax-cpu`, 0.083 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch64 (native batch layout)`): `pytorch-cpu` is 11.4x faster than the slowest successful cell (`jax-cpu`, 0.090 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch64 (native batch layout)`): `tenferro-eager` is 57.8x faster than the slowest successful cell (`jax-cpu`, 0.090 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch64 (native batch layout)`): `tenferro-trace` is 38.8x faster than the slowest successful cell (`jax-cpu`, 0.090 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch1024 (native batch layout)`): `tenferro-eager` is 16.8x faster than the slowest successful cell (`jax-cpu`, 0.227 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch1024 (native batch layout)`): `tenferro-trace` is 18.0x faster than the slowest successful cell (`jax-cpu`, 0.227 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch16 (native batch layout)`): `pytorch-cpu` is 11.6x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch16 (native batch layout)`): `tenferro-eager` is 58.7x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch16 (native batch layout)`): `tenferro-trace` is 35.3x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch64 (native batch layout)`): `tenferro-eager` is 48.1x faster than the slowest successful cell (`jax-cpu`, 0.090 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch64 (native batch layout)`): `tenferro-trace` is 27.9x faster than the slowest successful cell (`jax-cpu`, 0.090 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_solve` (f64, threads=4, shape=`2x2xbatch16 (native batch layout),rhs=1`): `tenferro-eager` is 11.2x faster than the slowest successful cell (`pytorch-cpu`, 0.056 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_solve` (f64, threads=4, shape=`2x2xbatch16 (native batch layout),rhs=1`): `tenferro-trace` is 12.2x faster than the slowest successful cell (`pytorch-cpu`, 0.056 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_solve` (f64, threads=4, shape=`4x4xbatch16 (native batch layout),rhs=1`): `tenferro-trace` is 11.0x faster than the slowest successful cell (`pytorch-cpu`, 0.051 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=4, shape=`4x4xbatch16 (native batch layout)`): `tenferro-trace` is 11.2x faster than the slowest successful cell (`pytorch-cpu`, 0.073 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`2x2`): `pytorch-cpu` is 20.4x faster than the slowest successful cell (`jax-cpu`, 0.153 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`2x2`): `tenferro-eager` is 98.9x faster than the slowest successful cell (`jax-cpu`, 0.153 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`2x2`): `tenferro-trace` is 38.8x faster than the slowest successful cell (`jax-cpu`, 0.153 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`4x4`): `tenferro-eager` is 31.2x faster than the slowest successful cell (`jax-cpu`, 0.064 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`4x4`): `tenferro-trace` is 15.7x faster than the slowest successful cell (`jax-cpu`, 0.064 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`8x8`): `tenferro-eager` is 48.8x faster than the slowest successful cell (`jax-cpu`, 0.093 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`8x8`): `tenferro-trace` is 21.2x faster than the slowest successful cell (`jax-cpu`, 0.093 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_eigh_jvp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 23.4x faster than the slowest successful cell (`pytorch-cpu`, 0.223 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_eigh_jvp` (f64, threads=4, shape=`4x4`): `tenferro-trace` is 12.3x faster than the slowest successful cell (`pytorch-cpu`, 0.223 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 32.5x faster than the slowest successful cell (`pytorch-cpu`, 0.290 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`2x2`): `tenferro-trace` is 10.6x faster than the slowest successful cell (`pytorch-cpu`, 0.290 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 32.9x faster than the slowest successful cell (`pytorch-cpu`, 0.276 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`4x4`): `tenferro-trace` is 16.2x faster than the slowest successful cell (`pytorch-cpu`, 0.276 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`8x8`): `jax-cpu` is 40.3x faster than the slowest successful cell (`pytorch-cpu`, 0.409 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`8x8`): `tenferro-trace` is 18.1x faster than the slowest successful cell (`pytorch-cpu`, 0.409 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 28.1x faster than the slowest successful cell (`pytorch-cpu`, 0.197 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 23.3x faster than the slowest successful cell (`pytorch-cpu`, 0.177 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=4, shape=`8x8`): `jax-cpu` is 27.6x faster than the slowest successful cell (`pytorch-cpu`, 0.305 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=4, shape=`8x8`): `tenferro-trace` is 15.9x faster than the slowest successful cell (`pytorch-cpu`, 0.305 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 14.0x faster than the slowest successful cell (`pytorch-cpu`, 0.105 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 20.0x faster than the slowest successful cell (`pytorch-cpu`, 0.176 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=4, shape=`8x8`): `jax-cpu` is 13.1x faster than the slowest successful cell (`pytorch-cpu`, 0.196 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 17.8x faster than the slowest successful cell (`pytorch-cpu`, 0.117 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 20.6x faster than the slowest successful cell (`pytorch-cpu`, 0.191 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=4, shape=`8x8`): `jax-cpu` is 14.2x faster than the slowest successful cell (`pytorch-cpu`, 0.224 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`2x2,rhs=1`): `jax-cpu` is 15.5x faster than the slowest successful cell (`pytorch-cpu`, 0.142 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`2x2,rhs=1`): `tenferro-trace` is 13.3x faster than the slowest successful cell (`pytorch-cpu`, 0.142 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`4x4,rhs=1`): `jax-cpu` is 24.1x faster than the slowest successful cell (`pytorch-cpu`, 0.155 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`4x4,rhs=1`): `tenferro-trace` is 14.3x faster than the slowest successful cell (`pytorch-cpu`, 0.155 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`8x8,rhs=1`): `jax-cpu` is 17.3x faster than the slowest successful cell (`pytorch-cpu`, 0.203 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`8x8,rhs=1`): `tenferro-trace` is 16.2x faster than the slowest successful cell (`pytorch-cpu`, 0.203 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_vjp` (f64, threads=4, shape=`8x8,rhs=1`): `jax-cpu` is 10.3x faster than the slowest successful cell (`pytorch-cpu`, 0.099 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_jvp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 10.4x faster than the slowest successful cell (`pytorch-cpu`, 0.134 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/qr` (f64, threads=4, shape=`4x4`): `tenferro-trace` is 12.6x faster than the slowest successful cell (`pytorch-cpu`, 0.032 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

### Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

No cell exceeded the conservative physical bound by more than 10x.
