# CPU Benchmark Results

- Target profile: `evo2-zen5-16c`
- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`
- Benchmark commit: `43d0c6c4349dc7d5e7b73123902b112c109f4486`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/evo2-zen5-16c/cpu/einsum/20261223_175340/cpu_ops_report.md`.


- Suite: `cpu/cpu_ops`
- Target profile: `evo2-zen5-16c`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/evo2-zen5-16c/cpu/einsum/20261223_175340/run.yaml`
- Timestamp: `2026-12-23T08:53:41.011987+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one CPU ops run under `data/results/evo2-zen5-16c/cpu/einsum/20261223_175340`.

- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

### CPU Information

- Model: `AMD RYZEN AI MAX+ 395 w/ Radeon 8060S`
- Vendor: `AuthenticAMD`
- Logical CPUs: `16`
- Sockets: `1`
- Cores per socket: `16`
- Threads per core: `1`
- NUMA nodes: `1`
- Transparent huge pages: `madvise (always [madvise] never)`
- Transparent huge page defrag: `madvise (always defer defer+madvise [madvise] never)`
- Python platform: `Linux-7.0.0-44-generic-x86_64-with-glibc2.39`
- L3 domains (shared CPUs): `0-7; 8-15`
- CPU boost: `disabled`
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

- PyTorch: BLAS provider `mkl`, version `2.12.0+cpu`, BLAS_INFO `mkl`, LAPACK_INFO `mkl`
  - linked BLAS/LAPACK libs: `/home/shinaoka/work/tenferro-bench-weekly/checkout/.venv/lib/python3.12/site-packages/torch/lib/libgomp.so.1`
- JAX: dot backend `xla_cpu`, version `0.10.1`, jaxlib `0.10.1`, default backend `cpu`, LAPACK provider `none_detected`


- CSV: `data/results/evo2-zen5-16c/cpu/einsum/20261223_175340/cpu_ops_t1_20261223_175340.csv`

### CPU Benchmark Items

Small rows use time/memory-bounded batches, normalized per operation. Tenferro eager/trace share a CPU execution scope outside timing. Eager primal and backward rows reuse a borrowed session entered before sampling. A backward row times the forward pass plus `EagerTensor::backward` run through that session's engine, one operation per sample; its gradients are checked against scalar references before timing, and accumulated gradients are cleared after every sample, outside timing. Raw JSONL records contain batch durations and operation counts.

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| batched | `batched_eigh` | f64 | 1 | `16x16xbatch1024 (native batch layout)` | - | 19.065 ± 0.006 | 19.142 ± 0.009 | 18.221 ± 0.027 | 22.535 ± 0.092 | - | - |
| batched | `batched_eigh` | f64 | 1 | `16x16xbatch16 (native batch layout)` | - | 0.291 ± 0.001 | 0.290 ± 0.000 | 0.273 ± 0.000 | 0.355 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 1 | `16x16xbatch256 (native batch layout)` | - | 4.749 ± 0.004 | 4.730 ± 0.009 | 4.557 ± 0.008 | 5.781 ± 0.004 | - | - |
| batched | `batched_eigh` | f64 | 1 | `16x16xbatch64 (native batch layout)` | - | 1.176 ± 0.001 | 1.174 ± 0.001 | 1.123 ± 0.002 | 1.423 ± 0.002 | - | - |
| batched | `batched_eigh` | f64 | 1 | `2x2xbatch1024 (native batch layout)` | - | 0.391 ± 0.000 | 0.391 ± 0.001 | 0.330 ± 0.001 | 0.285 ± 0.001 | - | - |
| batched | `batched_eigh` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.010 ± 0.000 | 0.009 ± 0.000 | 0.011 ± 0.000 | 0.011 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 1 | `2x2xbatch256 (native batch layout)` | - | 0.101 ± 0.000 | 0.100 ± 0.000 | 0.087 ± 0.000 | 0.074 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.028 ± 0.000 | 0.027 ± 0.000 | 0.026 ± 0.000 | 0.021 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 1 | `4x4xbatch1024 (native batch layout)` | - | 1.782 ± 0.002 | 1.779 ± 0.001 | 1.762 ± 0.002 | 1.752 ± 0.003 | - | - |
| batched | `batched_eigh` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.031 ± 0.000 | 0.030 ± 0.000 | 0.033 ± 0.000 | 0.035 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 1 | `4x4xbatch256 (native batch layout)` | - | 0.449 ± 0.001 | 0.447 ± 0.001 | 0.444 ± 0.000 | 0.443 ± 0.001 | - | - |
| batched | `batched_eigh` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.115 ± 0.000 | 0.114 ± 0.000 | 0.115 ± 0.000 | 0.113 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 1 | `8x8xbatch1024 (native batch layout)` | - | 5.270 ± 0.038 | 5.232 ± 0.006 | 5.278 ± 0.005 | 5.947 ± 0.008 | - | - |
| batched | `batched_eigh` | f64 | 1 | `8x8xbatch16 (native batch layout)` | - | 0.084 ± 0.000 | 0.083 ± 0.000 | 0.087 ± 0.000 | 0.096 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 1 | `8x8xbatch256 (native batch layout)` | - | 1.311 ± 0.003 | 1.307 ± 0.001 | 1.323 ± 0.002 | 1.485 ± 0.004 | - | - |
| batched | `batched_eigh` | f64 | 1 | `8x8xbatch64 (native batch layout)` | - | 0.328 ± 0.000 | 0.328 ± 0.000 | 0.334 ± 0.001 | 0.373 ± 0.000 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `16x16xbatch1024 (native batch layout)` | - | 0.211 ± 0.002 | 0.209 ± 0.002 | 0.670 ± 0.004 | 0.550 ± 0.030 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `16x16xbatch16 (native batch layout)` | - | 0.005 ± 0.000 | 0.006 ± 0.000 | 0.020 ± 0.000 | 0.098 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `16x16xbatch256 (native batch layout)` | - | 0.052 ± 0.001 | 0.053 ± 0.001 | 0.172 ± 0.001 | 0.142 ± 0.003 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `16x16xbatch64 (native batch layout)` | - | 0.015 ± 0.000 | 0.014 ± 0.000 | 0.049 ± 0.000 | 0.101 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `2x2xbatch1024 (native batch layout)` | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.029 ± 0.000 | 0.098 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.010 ± 0.000 | 0.094 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `2x2xbatch256 (native batch layout)` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.014 ± 0.000 | 0.097 ± 0.000 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.011 ± 0.000 | 0.096 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `4x4xbatch1024 (native batch layout)` | - | 0.021 ± 0.000 | 0.019 ± 0.000 | 0.107 ± 0.000 | 0.102 ± 0.000 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.011 ± 0.000 | 0.096 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `4x4xbatch256 (native batch layout)` | - | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.034 ± 0.000 | 0.098 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.016 ± 0.000 | 0.097 ± 0.000 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `8x8xbatch1024 (native batch layout)` | - | 0.113 ± 0.000 | 0.111 ± 0.001 | 0.158 ± 0.000 | 0.135 ± 0.002 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `8x8xbatch16 (native batch layout)` | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.012 ± 0.000 | 0.097 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `8x8xbatch256 (native batch layout)` | - | 0.030 ± 0.000 | 0.029 ± 0.000 | 0.046 ± 0.000 | 0.102 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `8x8xbatch64 (native batch layout)` | - | 0.009 ± 0.000 | 0.009 ± 0.000 | 0.019 ± 0.000 | 0.097 ± 0.001 | - | - |
| batched | `batched_qr` | f64 | 1 | `16x16xbatch1024 (native batch layout)` | - | 4.351 ± 0.008 | 4.391 ± 0.004 | 3.879 ± 0.020 | 5.565 ± 0.119 | - | - |
| batched | `batched_qr` | f64 | 1 | `16x16xbatch16 (native batch layout)` | - | 0.072 ± 0.000 | 0.071 ± 0.000 | 0.064 ± 0.000 | 0.089 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 1 | `16x16xbatch256 (native batch layout)` | - | 1.090 ± 0.002 | 1.090 ± 0.003 | 0.969 ± 0.004 | 1.408 ± 0.002 | - | - |
| batched | `batched_qr` | f64 | 1 | `16x16xbatch64 (native batch layout)` | - | 0.277 ± 0.000 | 0.276 ± 0.000 | 0.245 ± 0.001 | 0.344 ± 0.002 | - | - |
| batched | `batched_qr` | f64 | 1 | `2x2xbatch1024 (native batch layout)` | - | 0.230 ± 0.004 | 0.227 ± 0.000 | 0.163 ± 0.001 | 0.220 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.007 ± 0.000 | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.010 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 1 | `2x2xbatch256 (native batch layout)` | - | 0.059 ± 0.001 | 0.059 ± 0.000 | 0.044 ± 0.000 | 0.058 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.018 ± 0.000 | 0.017 ± 0.000 | 0.014 ± 0.000 | 0.021 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 1 | `4x4xbatch1024 (native batch layout)` | - | 0.555 ± 0.001 | 0.546 ± 0.001 | 0.445 ± 0.000 | 0.654 ± 0.001 | - | - |
| batched | `batched_qr` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.013 ± 0.000 | 0.012 ± 0.000 | 0.011 ± 0.000 | 0.017 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 1 | `4x4xbatch256 (native batch layout)` | - | 0.142 ± 0.000 | 0.139 ± 0.000 | 0.114 ± 0.000 | 0.166 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.039 ± 0.000 | 0.037 ± 0.000 | 0.032 ± 0.000 | 0.044 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 1 | `8x8xbatch1024 (native batch layout)` | - | 1.507 ± 0.010 | 1.523 ± 0.002 | 1.136 ± 0.004 | 1.822 ± 0.002 | - | - |
| batched | `batched_qr` | f64 | 1 | `8x8xbatch16 (native batch layout)` | - | 0.027 ± 0.000 | 0.026 ± 0.000 | 0.022 ± 0.000 | 0.032 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 1 | `8x8xbatch256 (native batch layout)` | - | 0.377 ± 0.003 | 0.381 ± 0.002 | 0.290 ± 0.001 | 0.454 ± 0.001 | - | - |
| batched | `batched_qr` | f64 | 1 | `8x8xbatch64 (native batch layout)` | - | 0.097 ± 0.000 | 0.097 ± 0.001 | 0.075 ± 0.000 | 0.116 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `16x16xbatch1024 (native batch layout),rhs=1` | - | 1.604 ± 0.009 | 1.476 ± 0.013 | 1.249 ± 0.007 | 1.885 ± 0.010 | - | - |
| batched | `batched_solve` | f64 | 1 | `16x16xbatch16 (native batch layout),rhs=1` | - | 0.030 ± 0.000 | 0.027 ± 0.000 | 0.032 ± 0.000 | 0.038 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `16x16xbatch256 (native batch layout),rhs=1` | - | 0.402 ± 0.002 | 0.369 ± 0.002 | 0.325 ± 0.002 | 0.472 ± 0.001 | - | - |
| batched | `batched_solve` | f64 | 1 | `16x16xbatch64 (native batch layout),rhs=1` | - | 0.105 ± 0.000 | 0.095 ± 0.000 | 0.090 ± 0.000 | 0.122 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `2x2xbatch1024 (native batch layout),rhs=1` | - | 0.149 ± 0.000 | 0.113 ± 0.000 | 0.070 ± 0.000 | 0.216 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.007 ± 0.000 | 0.005 ± 0.000 | 0.013 ± 0.000 | 0.010 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `2x2xbatch256 (native batch layout),rhs=1` | - | 0.041 ± 0.000 | 0.031 ± 0.000 | 0.027 ± 0.000 | 0.057 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.014 ± 0.000 | 0.011 ± 0.000 | 0.016 ± 0.000 | 0.017 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `4x4xbatch1024 (native batch layout),rhs=1` | - | 0.218 ± 0.004 | 0.184 ± 0.001 | 0.101 ± 0.000 | 0.314 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.008 ± 0.000 | 0.006 ± 0.000 | 0.014 ± 0.000 | 0.013 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `4x4xbatch256 (native batch layout),rhs=1` | - | 0.058 ± 0.000 | 0.049 ± 0.000 | 0.035 ± 0.000 | 0.082 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.018 ± 0.000 | 0.015 ± 0.000 | 0.019 ± 0.000 | 0.025 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `8x8xbatch1024 (native batch layout),rhs=1` | - | 0.557 ± 0.000 | 0.514 ± 0.001 | 0.361 ± 0.001 | 0.665 ± 0.002 | - | - |
| batched | `batched_solve` | f64 | 1 | `8x8xbatch16 (native batch layout),rhs=1` | - | 0.014 ± 0.000 | 0.012 ± 0.000 | 0.018 ± 0.000 | 0.015 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `8x8xbatch256 (native batch layout),rhs=1` | - | 0.144 ± 0.000 | 0.131 ± 0.000 | 0.100 ± 0.000 | 0.166 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `8x8xbatch64 (native batch layout),rhs=1` | - | 0.040 ± 0.000 | 0.035 ± 0.000 | 0.035 ± 0.000 | 0.047 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 1 | `16x16xbatch1024 (native batch layout)` | - | 32.599 ± 0.010 | 32.686 ± 0.015 | 40.027 ± 0.036 | 39.790 ± 0.107 | - | - |
| batched | `batched_svd` | f64 | 1 | `16x16xbatch16 (native batch layout)` | - | 0.506 ± 0.000 | 0.507 ± 0.000 | 0.613 ± 0.001 | 0.631 ± 0.001 | - | - |
| batched | `batched_svd` | f64 | 1 | `16x16xbatch256 (native batch layout)` | - | 8.152 ± 0.004 | 8.179 ± 0.005 | 10.021 ± 0.004 | 10.094 ± 0.022 | - | - |
| batched | `batched_svd` | f64 | 1 | `16x16xbatch64 (native batch layout)` | - | 2.043 ± 0.006 | 2.041 ± 0.001 | 2.501 ± 0.002 | 2.512 ± 0.005 | - | - |
| batched | `batched_svd` | f64 | 1 | `2x2xbatch1024 (native batch layout)` | - | 0.889 ± 0.001 | 0.888 ± 0.001 | 0.953 ± 0.002 | 1.050 ± 0.002 | - | - |
| batched | `batched_svd` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.018 ± 0.000 | 0.017 ± 0.000 | 0.021 ± 0.000 | 0.025 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 1 | `2x2xbatch256 (native batch layout)` | - | 0.226 ± 0.000 | 0.224 ± 0.000 | 0.243 ± 0.000 | 0.262 ± 0.003 | - | - |
| batched | `batched_svd` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.060 ± 0.000 | 0.059 ± 0.000 | 0.066 ± 0.000 | 0.073 ± 0.001 | - | - |
| batched | `batched_svd` | f64 | 1 | `4x4xbatch1024 (native batch layout)` | - | 2.897 ± 0.002 | 2.918 ± 0.003 | 3.619 ± 0.003 | 3.364 ± 0.010 | - | - |
| batched | `batched_svd` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.049 ± 0.000 | 0.048 ± 0.000 | 0.063 ± 0.000 | 0.061 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 1 | `4x4xbatch256 (native batch layout)` | - | 0.730 ± 0.000 | 0.726 ± 0.000 | 0.912 ± 0.001 | 0.842 ± 0.003 | - | - |
| batched | `batched_svd` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.185 ± 0.000 | 0.184 ± 0.000 | 0.231 ± 0.000 | 0.213 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 1 | `8x8xbatch1024 (native batch layout)` | - | 8.983 ± 0.021 | 8.984 ± 0.008 | 12.268 ± 0.009 | 10.714 ± 0.024 | - | - |
| batched | `batched_svd` | f64 | 1 | `8x8xbatch16 (native batch layout)` | - | 0.143 ± 0.000 | 0.142 ± 0.000 | 0.195 ± 0.000 | 0.171 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 1 | `8x8xbatch256 (native batch layout)` | - | 2.249 ± 0.001 | 2.253 ± 0.002 | 3.070 ± 0.003 | 2.692 ± 0.002 | - | - |
| batched | `batched_svd` | f64 | 1 | `8x8xbatch64 (native batch layout)` | - | 0.565 ± 0.001 | 0.564 ± 0.000 | 0.769 ± 0.001 | 0.674 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `16x16xbatch1024 (native batch layout)` | - | 0.856 ± 0.003 | 0.736 ± 0.003 | 6.486 ± 0.010 | 1.754 ± 0.010 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `16x16xbatch16 (native batch layout)` | - | 0.029 ± 0.000 | 0.019 ± 0.000 | 0.173 ± 0.001 | 0.029 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `16x16xbatch256 (native batch layout)` | - | 0.220 ± 0.002 | 0.186 ± 0.002 | 1.684 ± 0.006 | 0.406 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `16x16xbatch64 (native batch layout)` | - | 0.067 ± 0.001 | 0.051 ± 0.000 | 0.481 ± 0.001 | 0.105 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `2x2xbatch1024 (native batch layout)` | - | 0.023 ± 0.000 | 0.014 ± 0.000 | 0.125 ± 0.000 | 0.018 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.017 ± 0.000 | 0.008 ± 0.000 | 0.067 ± 0.000 | 0.008 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `2x2xbatch256 (native batch layout)` | - | 0.019 ± 0.000 | 0.009 ± 0.000 | 0.082 ± 0.000 | 0.014 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.018 ± 0.000 | 0.008 ± 0.000 | 0.070 ± 0.000 | 0.013 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `4x4xbatch1024 (native batch layout)` | - | 0.087 ± 0.000 | 0.070 ± 0.000 | 0.369 ± 0.000 | 0.355 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.018 ± 0.000 | 0.009 ± 0.000 | 0.071 ± 0.000 | 0.013 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `4x4xbatch256 (native batch layout)` | - | 0.035 ± 0.000 | 0.023 ± 0.000 | 0.142 ± 0.001 | 0.092 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.022 ± 0.000 | 0.012 ± 0.000 | 0.087 ± 0.000 | 0.026 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `8x8xbatch1024 (native batch layout)` | - | 0.410 ± 0.003 | 0.374 ± 0.000 | 4.666 ± 0.017 | 0.618 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `8x8xbatch16 (native batch layout)` | - | 0.023 ± 0.000 | 0.014 ± 0.000 | 0.141 ± 0.000 | 0.014 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `8x8xbatch256 (native batch layout)` | - | 0.113 ± 0.001 | 0.098 ± 0.000 | 1.250 ± 0.005 | 0.154 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `8x8xbatch64 (native batch layout)` | - | 0.041 ± 0.000 | 0.031 ± 0.000 | 0.360 ± 0.001 | 0.041 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `16x16xbatch1024 (native batch layout),rhs=1` | - | 2.139 ± 0.010 | 5.528 ± 0.021 | 2.530 ± 0.138 | 3.180 ± 0.005 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `16x16xbatch16 (native batch layout),rhs=1` | - | 0.057 ± 0.001 | 0.105 ± 0.000 | 0.089 ± 0.001 | 0.060 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `16x16xbatch256 (native batch layout),rhs=1` | - | 0.555 ± 0.002 | 1.400 ± 0.006 | 0.673 ± 0.005 | 0.791 ± 0.002 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `16x16xbatch64 (native batch layout),rhs=1` | - | 0.155 ± 0.001 | 0.366 ± 0.002 | 0.206 ± 0.001 | 0.206 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `2x2xbatch1024 (native batch layout),rhs=1` | - | 0.269 ± 0.003 | 0.524 ± 0.000 | 0.148 ± 0.000 | 0.447 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.027 ± 0.000 | 0.028 ± 0.000 | 0.049 ± 0.000 | 0.018 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `2x2xbatch256 (native batch layout),rhs=1` | - | 0.085 ± 0.000 | 0.146 ± 0.000 | 0.073 ± 0.000 | 0.116 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.039 ± 0.000 | 0.052 ± 0.000 | 0.054 ± 0.000 | 0.034 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `4x4xbatch1024 (native batch layout),rhs=1` | - | 0.352 ± 0.002 | 0.764 ± 0.001 | 0.235 ± 0.001 | 0.643 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.029 ± 0.001 | 0.032 ± 0.000 | 0.051 ± 0.000 | 0.017 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `4x4xbatch256 (native batch layout),rhs=1` | - | 0.105 ± 0.001 | 0.205 ± 0.000 | 0.096 ± 0.000 | 0.166 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.044 ± 0.001 | 0.067 ± 0.000 | 0.061 ± 0.000 | 0.047 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `8x8xbatch1024 (native batch layout),rhs=1` | - | 0.819 ± 0.001 | 2.013 ± 0.009 | 0.843 ± 0.001 | 1.196 ± 0.002 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `8x8xbatch16 (native batch layout),rhs=1` | - | 0.036 ± 0.001 | 0.051 ± 0.000 | 0.060 ± 0.000 | 0.026 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `8x8xbatch256 (native batch layout),rhs=1` | - | 0.222 ± 0.002 | 0.516 ± 0.002 | 0.248 ± 0.000 | 0.304 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `8x8xbatch64 (native batch layout),rhs=1` | - | 0.073 ± 0.000 | 0.144 ± 0.000 | 0.099 ± 0.000 | 0.083 ± 0.001 | - | - |
| large | `eigh` | f64 | 1 | `1024x1024` | - | 101.796 ± 0.134 | 102.219 ± 0.138 | 260.006 ± 0.491 | 174.125 ± 1.658 | - | - |
| large | `eigh` | f64 | 1 | `128x128` | - | 1.171 ± 0.001 | 1.186 ± 0.004 | 1.226 ± 0.003 | 1.158 ± 0.004 | - | - |
| large | `eigh` | f64 | 1 | `256x256` | - | 3.692 ± 0.006 | 3.714 ± 0.114 | 6.540 ± 0.006 | 5.403 ± 0.014 | - | - |
| large | `eigh` | f64 | 1 | `512x512` | - | 17.366 ± 0.007 | 17.521 ± 0.016 | 41.133 ± 0.035 | 35.848 ± 0.067 | - | - |
| large | `eigh` | f64 | 1 | `64x64` | - | 0.253 ± 0.000 | 0.252 ± 0.000 | 0.266 ± 0.000 | 0.292 ± 0.000 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `1024x1024` | - | 265.573 ± 0.495 | 194.140 ± 0.820 | 449.858 ± 3.698 | 284.376 ± 0.263 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `256x256` | - | 8.476 ± 0.223 | 6.660 ± 0.015 | 9.333 ± 0.016 | 7.038 ± 0.010 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `512x512` | - | 42.626 ± 0.141 | 33.178 ± 0.051 | 69.346 ± 0.209 | 47.771 ± 0.042 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `1024x1024` | - | 168.140 ± 0.299 | 193.081 ± 0.712 | 317.150 ± 0.574 | 286.870 ± 0.540 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `256x256` | - | 4.704 ± 0.035 | 6.631 ± 0.006 | 7.566 ± 0.017 | 7.056 ± 0.018 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `512x512` | - | 27.161 ± 0.038 | 33.122 ± 0.069 | 51.292 ± 0.267 | 48.020 ± 0.681 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 1 | `1024x1024` | - | 271.953 ± 0.361 | 132.177 ± 0.041 | 582.419 ± 8.595 | 213.437 ± 0.484 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 1 | `256x256` | - | 5.033 ± 0.013 | 2.873 ± 0.005 | 9.149 ± 0.017 | 3.871 ± 0.113 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 1 | `512x512` | - | 35.763 ± 0.045 | 18.268 ± 0.029 | 82.950 ± 0.807 | 31.803 ± 0.066 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 1 | `1024x1024` | - | 278.433 ± 1.496 | 156.326 ± 0.253 | 288.104 ± 0.943 | 205.784 ± 0.484 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 1 | `256x256` | - | 4.709 ± 0.008 | 3.002 ± 0.002 | 4.912 ± 0.009 | 3.881 ± 0.012 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 1 | `512x512` | - | 35.308 ± 0.024 | 21.231 ± 0.041 | 43.866 ± 1.682 | 30.495 ± 0.019 | - | - |
| large | `grad_sum_matmul` | f64 | 1 | `1024x1024` | - | 24.103 ± 0.026 | 24.082 ± 0.018 | 61.466 ± 0.199 | 51.292 ± 0.032 | - | - |
| large | `grad_sum_matmul` | f64 | 1 | `128x128` | - | 0.053 ± 0.000 | 0.052 ± 0.000 | 0.125 ± 0.000 | 0.120 ± 0.001 | - | - |
| large | `grad_sum_matmul` | f64 | 1 | `256x256` | - | 0.391 ± 0.001 | 0.387 ± 0.000 | 0.862 ± 0.001 | 0.847 ± 0.001 | - | - |
| large | `grad_sum_matmul` | f64 | 1 | `512x512` | - | 2.964 ± 0.002 | 2.970 ± 0.002 | 8.020 ± 0.019 | 6.546 ± 0.015 | - | - |
| large | `grad_sum_matmul` | f64 | 1 | `64x64` | - | 0.010 ± 0.000 | 0.010 ± 0.000 | 0.021 ± 0.000 | 0.023 ± 0.000 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 1 | `1024x1024` | - | 87.603 ± 0.083 | 83.098 ± 0.061 | 168.758 ± 3.094 | 153.603 ± 0.212 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 1 | `128x128` | - | 0.186 ± 0.001 | 0.158 ± 0.000 | 0.399 ± 0.001 | 0.333 ± 0.000 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 1 | `256x256` | - | 1.225 ± 0.005 | 1.181 ± 0.002 | 2.576 ± 0.003 | 2.481 ± 0.004 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 1 | `512x512` | - | 10.708 ± 0.030 | 10.311 ± 0.011 | 22.400 ± 0.046 | 19.436 ± 0.010 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 1 | `64x64` | - | 0.039 ± 0.000 | 0.028 ± 0.000 | 0.081 ± 0.000 | 0.051 ± 0.001 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 1 | `1024x1024` | - | 419.038 ± 0.251 | 227.046 ± 0.281 | 385.943 ± 6.381 | 277.820 ± 3.197 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 1 | `256x256` | - | 7.235 ± 0.074 | 4.762 ± 0.005 | 6.969 ± 0.015 | 5.387 ± 0.034 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 1 | `512x512` | - | 56.350 ± 0.481 | 33.130 ± 0.025 | 64.215 ± 1.854 | 39.538 ± 0.036 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 1 | `1024x1024` | - | 357.519 ± 0.948 | 222.337 ± 0.155 | 381.613 ± 7.744 | 306.183 ± 4.395 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 1 | `256x256` | - | 5.700 ± 0.020 | 4.627 ± 0.028 | 6.998 ± 0.021 | 5.545 ± 0.034 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 1 | `512x512` | - | 46.928 ± 0.034 | 32.349 ± 0.025 | 61.147 ± 1.628 | 44.201 ± 0.035 | - | - |
| large | `grad_sum_solve_backward` | f64 | 1 | `1024x1024,rhs=1` | - | 11.416 ± 0.192 | 33.149 ± 0.034 | 37.293 ± 0.145 | 19.258 ± 0.065 | - | - |
| large | `grad_sum_solve_backward` | f64 | 1 | `128x128,rhs=1` | - | 0.095 ± 0.002 | 0.206 ± 0.001 | 0.169 ± 0.001 | 0.123 ± 0.001 | - | - |
| large | `grad_sum_solve_backward` | f64 | 1 | `256x256,rhs=1` | - | 0.347 ± 0.004 | 0.926 ± 0.004 | 0.734 ± 0.002 | 0.525 ± 0.003 | - | - |
| large | `grad_sum_solve_backward` | f64 | 1 | `512x512,rhs=1` | - | 1.747 ± 0.046 | 5.158 ± 0.008 | 6.119 ± 0.010 | 3.511 ± 0.010 | - | - |
| large | `grad_sum_solve_backward` | f64 | 1 | `64x64,rhs=1` | - | 0.042 ± 0.002 | 0.068 ± 0.000 | 0.073 ± 0.000 | 0.040 ± 0.000 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 1 | `1024x1024,rhs=1` | - | 23.292 ± 0.047 | 22.483 ± 0.021 | 36.160 ± 0.099 | 18.919 ± 0.024 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 1 | `256x256,rhs=1` | - | 0.641 ± 0.002 | 0.634 ± 0.003 | 0.899 ± 0.012 | 0.504 ± 0.010 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 1 | `512x512,rhs=1` | - | 3.520 ± 0.046 | 3.442 ± 0.004 | 6.097 ± 0.021 | 3.394 ± 0.018 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 1 | `1024x1024,rhs=1` | - | 11.112 ± 0.025 | 21.874 ± 0.019 | 62.354 ± 0.341 | 18.490 ± 0.040 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 1 | `256x256,rhs=1` | - | 0.345 ± 0.001 | 0.628 ± 0.001 | 1.309 ± 0.008 | 0.518 ± 0.001 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 1 | `512x512,rhs=1` | - | 1.790 ± 0.007 | 3.440 ± 0.006 | 9.841 ± 0.014 | 3.428 ± 0.012 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 1 | `1024x1024` | - | 397.290 ± 2.436 | 563.060 ± 1.896 | 697.053 ± 4.082 | 591.192 ± 8.431 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 1 | `128x128` | - | 1.935 ± 0.007 | 2.776 ± 0.005 | 2.680 ± 0.008 | 2.248 ± 0.005 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 1 | `256x256` | - | 9.527 ± 0.021 | 14.218 ± 0.032 | 14.335 ± 0.027 | 12.444 ± 0.010 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 1 | `512x512` | - | 59.251 ± 0.067 | 86.446 ± 0.818 | 110.854 ± 0.880 | 101.722 ± 0.594 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 1 | `64x64` | - | 0.501 ± 0.004 | 0.695 ± 0.001 | 0.571 ± 0.002 | 0.488 ± 0.000 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `1024x1024` | - | 769.072 ± 2.108 | 560.946 ± 2.369 | 846.626 ± 4.554 | 582.563 ± 0.527 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `256x256` | - | 18.324 ± 0.026 | 14.199 ± 0.032 | 17.026 ± 0.028 | 12.385 ± 0.032 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `512x512` | - | 120.503 ± 1.139 | 88.018 ± 2.256 | 134.133 ± 1.521 | 102.056 ± 0.207 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `1024x1024` | - | 396.246 ± 2.325 | 563.206 ± 1.783 | 653.806 ± 4.367 | 587.066 ± 2.441 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `256x256` | - | 9.557 ± 0.015 | 14.220 ± 0.041 | 14.255 ± 0.022 | 12.401 ± 0.024 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `512x512` | - | 61.424 ± 0.721 | 87.120 ± 0.528 | 111.422 ± 0.649 | 101.835 ± 0.626 | - | - |
| large | `matmul` | f64 | 1 | `1024x1024` | - | 24.053 ± 0.017 | 23.811 ± 0.010 | 56.320 ± 0.147 | 50.875 ± 0.043 | - | - |
| large | `matmul` | f64 | 1 | `128x128` | - | 0.050 ± 0.000 | 0.050 ± 0.000 | 0.138 ± 0.001 | 0.107 ± 0.000 | - | - |
| large | `matmul` | f64 | 1 | `256x256` | - | 0.386 ± 0.001 | 0.384 ± 0.001 | 0.905 ± 0.002 | 0.891 ± 0.003 | - | - |
| large | `matmul` | f64 | 1 | `512x512` | - | 2.941 ± 0.003 | 2.937 ± 0.002 | 7.976 ± 0.012 | 6.427 ± 0.009 | - | - |
| large | `matmul_rect` | f64 | 1 | `1024x256 * 256x1024` | - | 5.997 ± 0.005 | 5.982 ± 0.004 | 15.299 ± 0.090 | 12.659 ± 0.014 | - | - |
| large | `matmul_rect` | f64 | 1 | `256x1024 * 1024x256` | - | 1.484 ± 0.002 | 1.493 ± 0.002 | 3.377 ± 0.005 | 3.286 ± 0.005 | - | - |
| large | `qr` | f64 | 1 | `1024x1024` | - | 53.143 ± 0.056 | 53.126 ± 0.096 | 138.428 ± 0.299 | 92.566 ± 0.084 | - | - |
| large | `qr` | f64 | 1 | `128x128` | - | 0.266 ± 0.002 | 0.266 ± 0.000 | 0.543 ± 0.001 | 0.466 ± 0.001 | - | - |
| large | `qr` | f64 | 1 | `256x256` | - | 1.389 ± 0.003 | 1.383 ± 0.004 | 3.219 ± 0.007 | 2.155 ± 0.006 | - | - |
| large | `qr` | f64 | 1 | `512x512` | - | 8.241 ± 0.024 | 8.196 ± 0.038 | 24.999 ± 0.029 | 16.925 ± 0.036 | - | - |
| large | `qr` | f64 | 1 | `64x64` | - | 0.060 ± 0.000 | 0.059 ± 0.000 | 0.089 ± 0.000 | 0.075 ± 0.000 | - | - |
| large | `solve` | f64 | 1 | `1024x1024,rhs=1` | - | 10.755 ± 0.007 | 10.575 ± 0.020 | 36.182 ± 0.086 | 18.959 ± 0.044 | - | - |
| large | `solve` | f64 | 1 | `1024x1024,rhs=16` | - | 11.282 ± 0.016 | 11.025 ± 0.007 | 37.931 ± 0.115 | 19.552 ± 0.072 | - | - |
| large | `solve` | f64 | 1 | `1024x1024,rhs=64` | - | 12.935 ± 0.008 | 12.451 ± 0.007 | 41.659 ± 0.134 | 21.670 ± 0.152 | - | - |
| large | `solve` | f64 | 1 | `128x128,rhs=1` | - | 0.064 ± 0.000 | 0.059 ± 0.000 | 0.116 ± 0.000 | 0.103 ± 0.000 | - | - |
| large | `solve` | f64 | 1 | `128x128,rhs=16` | - | 0.079 ± 0.000 | 0.067 ± 0.000 | 0.152 ± 0.001 | 0.193 ± 0.004 | - | - |
| large | `solve` | f64 | 1 | `128x128,rhs=64` | - | 0.130 ± 0.000 | 0.097 ± 0.001 | 0.243 ± 0.003 | 0.287 ± 0.004 | - | - |
| large | `solve` | f64 | 1 | `256x256,rhs=1` | - | 0.304 ± 0.002 | 0.282 ± 0.000 | 0.653 ± 0.002 | 0.477 ± 0.001 | - | - |
| large | `solve` | f64 | 1 | `256x256,rhs=16` | - | 0.346 ± 0.004 | 0.309 ± 0.002 | 0.748 ± 0.003 | 0.620 ± 0.005 | - | - |
| large | `solve` | f64 | 1 | `256x256,rhs=64` | - | 0.503 ± 0.006 | 0.412 ± 0.003 | 1.032 ± 0.006 | 0.871 ± 0.004 | - | - |
| large | `solve` | f64 | 1 | `512x512,rhs=1` | - | 1.715 ± 0.008 | 1.662 ± 0.003 | 5.821 ± 0.017 | 3.393 ± 0.012 | - | - |
| large | `solve` | f64 | 1 | `512x512,rhs=16` | - | 1.872 ± 0.003 | 1.787 ± 0.005 | 6.236 ± 0.018 | 3.607 ± 0.012 | - | - |
| large | `solve` | f64 | 1 | `512x512,rhs=64` | - | 2.416 ± 0.013 | 2.223 ± 0.004 | 7.325 ± 0.005 | 4.305 ± 0.010 | - | - |
| large | `solve` | f64 | 1 | `64x64,rhs=1` | - | 0.019 ± 0.000 | 0.017 ± 0.000 | 0.035 ± 0.000 | 0.030 ± 0.001 | - | - |
| large | `solve` | f64 | 1 | `64x64,rhs=16` | - | 0.026 ± 0.000 | 0.020 ± 0.000 | 0.045 ± 0.000 | 0.050 ± 0.001 | - | - |
| large | `solve` | f64 | 1 | `64x64,rhs=64` | - | 0.048 ± 0.000 | 0.029 ± 0.000 | 0.077 ± 0.001 | 0.136 ± 0.000 | - | - |
| large | `svd` | f64 | 1 | `1024x1024` | - | 351.700 ± 1.330 | 337.622 ± 0.434 | 593.833 ± 3.674 | 470.283 ± 3.893 | - | - |
| large | `svd` | f64 | 1 | `128x128` | - | 1.809 ± 0.002 | 1.814 ± 0.002 | 2.363 ± 0.003 | 2.015 ± 0.003 | - | - |
| large | `svd` | f64 | 1 | `256x256` | - | 8.796 ± 0.021 | 8.774 ± 0.025 | 12.987 ± 0.016 | 10.765 ± 0.016 | - | - |
| large | `svd` | f64 | 1 | `512x512` | - | 53.909 ± 1.922 | 55.377 ± 0.084 | 90.130 ± 0.126 | 84.052 ± 0.530 | - | - |
| large | `svd` | f64 | 1 | `64x64` | - | 0.456 ± 0.000 | 0.458 ± 0.000 | 0.503 ± 0.001 | 0.453 ± 0.000 | - | - |
| small | `eigh` | f64 | 1 | `16x16` | - | 0.021 ± 0.000 | 0.020 ± 0.000 | 0.022 ± 0.000 | 0.030 ± 0.000 | - | - |
| small | `eigh` | f64 | 1 | `2x2` | - | 0.004 ± 0.000 | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `eigh` | f64 | 1 | `32x32` | - | 0.070 ± 0.000 | 0.068 ± 0.000 | 0.071 ± 0.000 | 0.082 ± 0.000 | - | - |
| small | `eigh` | f64 | 1 | `4x4` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `eigh` | f64 | 1 | `8x8` | - | 0.009 ± 0.000 | 0.008 ± 0.000 | 0.010 ± 0.000 | 0.013 ± 0.000 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 1 | `16x16` | - | 0.002 ± 0.000 | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.096 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 1 | `2x2` | - | 0.002 ± 0.000 | 0.005 ± 0.000 | 0.009 ± 0.000 | 0.093 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 1 | `32x32` | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.013 ± 0.000 | 0.097 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 1 | `4x4` | - | 0.002 ± 0.000 | 0.005 ± 0.000 | 0.009 ± 0.000 | 0.094 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 1 | `8x8` | - | 0.002 ± 0.000 | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.095 ± 0.001 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `16x16` | - | 0.063 ± 0.000 | 0.045 ± 0.000 | 0.103 ± 0.002 | 0.027 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `2x2` | - | 0.027 ± 0.000 | 0.017 ± 0.000 | 0.079 ± 0.001 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `32x32` | - | 0.164 ± 0.000 | 0.122 ± 0.000 | 0.165 ± 0.004 | 0.087 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `4x4` | - | 0.030 ± 0.000 | 0.019 ± 0.000 | 0.081 ± 0.002 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `8x8` | - | 0.037 ± 0.000 | 0.025 ± 0.000 | 0.086 ± 0.001 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `16x16` | - | 0.041 ± 0.000 | 0.043 ± 0.000 | 0.087 ± 0.001 | 0.028 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `2x2` | - | 0.023 ± 0.000 | 0.015 ± 0.000 | 0.067 ± 0.001 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `32x32` | - | 0.093 ± 0.000 | 0.120 ± 0.000 | 0.142 ± 0.000 | 0.088 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `4x4` | - | 0.025 ± 0.000 | 0.017 ± 0.000 | 0.069 ± 0.000 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `8x8` | - | 0.029 ± 0.000 | 0.023 ± 0.000 | 0.074 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 1 | `16x16` | - | 0.075 ± 0.000 | 0.027 ± 0.000 | 0.141 ± 0.001 | 0.014 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 1 | `2x2` | - | 0.064 ± 0.000 | 0.021 ± 0.000 | 0.126 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 1 | `32x32` | - | 0.097 ± 0.000 | 0.044 ± 0.000 | 0.177 ± 0.004 | 0.025 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 1 | `4x4` | - | 0.066 ± 0.000 | 0.022 ± 0.000 | 0.126 ± 0.002 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 1 | `8x8` | - | 0.070 ± 0.000 | 0.023 ± 0.000 | 0.128 ± 0.001 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 1 | `16x16` | - | 0.064 ± 0.000 | 0.027 ± 0.000 | 0.110 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 1 | `2x2` | - | 0.055 ± 0.000 | 0.020 ± 0.000 | 0.101 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 1 | `32x32` | - | 0.083 ± 0.000 | 0.043 ± 0.000 | 0.136 ± 0.001 | 0.026 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 1 | `4x4` | - | 0.056 ± 0.000 | 0.021 ± 0.000 | 0.101 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 1 | `8x8` | - | 0.059 ± 0.000 | 0.022 ± 0.000 | 0.103 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 1 | `16x16` | - | 0.018 ± 0.000 | 0.008 ± 0.000 | 0.030 ± 0.000 | 0.012 ± 0.001 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 1 | `2x2` | - | 0.016 ± 0.001 | 0.007 ± 0.000 | 0.027 ± 0.000 | 0.008 ± 0.001 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 1 | `32x32` | - | 0.021 ± 0.001 | 0.011 ± 0.000 | 0.038 ± 0.000 | 0.013 ± 0.002 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 1 | `4x4` | - | 0.016 ± 0.000 | 0.007 ± 0.000 | 0.028 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 1 | `8x8` | - | 0.017 ± 0.000 | 0.008 ± 0.000 | 0.028 ± 0.000 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 1 | `16x16` | - | 0.075 ± 0.000 | 0.039 ± 0.000 | 0.101 ± 0.001 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 1 | `2x2` | - | 0.059 ± 0.000 | 0.027 ± 0.000 | 0.091 ± 0.002 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 1 | `32x32` | - | 0.114 ± 0.000 | 0.067 ± 0.000 | 0.129 ± 0.001 | 0.033 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 1 | `4x4` | - | 0.061 ± 0.000 | 0.028 ± 0.000 | 0.090 ± 0.002 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 1 | `8x8` | - | 0.066 ± 0.000 | 0.031 ± 0.000 | 0.093 ± 0.002 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 1 | `16x16` | - | 0.065 ± 0.000 | 0.039 ± 0.000 | 0.106 ± 0.001 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 1 | `2x2` | - | 0.054 ± 0.000 | 0.027 ± 0.000 | 0.093 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 1 | `32x32` | - | 0.092 ± 0.001 | 0.067 ± 0.000 | 0.130 ± 0.001 | 0.033 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 1 | `4x4` | - | 0.056 ± 0.000 | 0.028 ± 0.000 | 0.095 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 1 | `8x8` | - | 0.059 ± 0.000 | 0.031 ± 0.000 | 0.096 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 1 | `16x16,rhs=1` | - | 0.025 ± 0.001 | 0.026 ± 0.000 | 0.046 ± 0.000 | 0.014 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 1 | `2x2,rhs=1` | - | 0.023 ± 0.000 | 0.020 ± 0.000 | 0.043 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 1 | `32x32,rhs=1` | - | 0.029 ± 0.001 | 0.036 ± 0.000 | 0.052 ± 0.000 | 0.015 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 1 | `4x4,rhs=1` | - | 0.023 ± 0.000 | 0.020 ± 0.000 | 0.043 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 1 | `8x8,rhs=1` | - | 0.024 ± 0.000 | 0.022 ± 0.000 | 0.044 ± 0.000 | 0.012 ± 0.001 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 1 | `16x16,rhs=1` | - | 0.031 ± 0.000 | 0.017 ± 0.000 | 0.219 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 1 | `2x2,rhs=1` | - | 0.027 ± 0.000 | 0.014 ± 0.000 | 0.213 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 1 | `32x32,rhs=1` | - | 0.040 ± 0.000 | 0.023 ± 0.000 | 0.231 ± 0.003 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 1 | `4x4,rhs=1` | - | 0.027 ± 0.000 | 0.013 ± 0.000 | 0.213 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 1 | `8x8,rhs=1` | - | 0.029 ± 0.000 | 0.015 ± 0.000 | 0.214 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 1 | `16x16,rhs=1` | - | 0.026 ± 0.000 | 0.017 ± 0.000 | 0.094 ± 0.001 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 1 | `2x2,rhs=1` | - | 0.023 ± 0.000 | 0.014 ± 0.000 | 0.091 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 1 | `32x32,rhs=1` | - | 0.029 ± 0.000 | 0.024 ± 0.000 | 0.107 ± 0.001 | 0.015 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 1 | `4x4,rhs=1` | - | 0.023 ± 0.000 | 0.014 ± 0.000 | 0.090 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 1 | `8x8,rhs=1` | - | 0.024 ± 0.000 | 0.015 ± 0.000 | 0.092 ± 0.001 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 1 | `16x16` | - | 0.052 ± 0.001 | 0.057 ± 0.000 | 0.070 ± 0.000 | 0.045 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 1 | `2x2` | - | 0.020 ± 0.000 | 0.012 ± 0.000 | 0.031 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 1 | `32x32` | - | 0.148 ± 0.003 | 0.190 ± 0.000 | 0.169 ± 0.000 | 0.134 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 1 | `4x4` | - | 0.023 ± 0.000 | 0.015 ± 0.000 | 0.034 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 1 | `8x8` | - | 0.029 ± 0.000 | 0.025 ± 0.000 | 0.044 ± 0.000 | 0.015 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `16x16` | - | 0.090 ± 0.000 | 0.058 ± 0.000 | 0.170 ± 0.003 | 0.045 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `2x2` | - | 0.025 ± 0.000 | 0.012 ± 0.000 | 0.118 ± 0.002 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `32x32` | - | 0.278 ± 0.001 | 0.193 ± 0.000 | 0.284 ± 0.003 | 0.132 ± 0.001 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `4x4` | - | 0.029 ± 0.000 | 0.016 ± 0.000 | 0.121 ± 0.001 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `8x8` | - | 0.042 ± 0.000 | 0.025 ± 0.000 | 0.134 ± 0.001 | 0.015 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `16x16` | - | 0.053 ± 0.000 | 0.057 ± 0.000 | 0.117 ± 0.001 | 0.045 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `2x2` | - | 0.021 ± 0.000 | 0.012 ± 0.000 | 0.075 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `32x32` | - | 0.149 ± 0.000 | 0.190 ± 0.000 | 0.220 ± 0.004 | 0.134 ± 0.001 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `4x4` | - | 0.023 ± 0.000 | 0.015 ± 0.000 | 0.078 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `8x8` | - | 0.029 ± 0.000 | 0.025 ± 0.000 | 0.089 ± 0.001 | 0.015 ± 0.000 | - | - |
| small | `matmul` | f64 | 1 | `16x16` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `matmul` | f64 | 1 | `2x2` | - | 0.001 ± 0.000 | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.005 ± 0.000 | - | - |
| small | `matmul` | f64 | 1 | `32x32` | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `matmul` | f64 | 1 | `4x4` | - | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.005 ± 0.000 | - | - |
| small | `matmul` | f64 | 1 | `64x64` | - | 0.008 ± 0.000 | 0.009 ± 0.000 | 0.023 ± 0.000 | 0.021 ± 0.001 | - | - |
| small | `matmul` | f64 | 1 | `8x8` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `qr` | f64 | 1 | `16x16` | - | 0.008 ± 0.000 | 0.007 ± 0.000 | 0.008 ± 0.000 | 0.013 ± 0.000 | - | - |
| small | `qr` | f64 | 1 | `2x2` | - | 0.004 ± 0.000 | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `qr` | f64 | 1 | `32x32` | - | 0.019 ± 0.000 | 0.018 ± 0.000 | 0.021 ± 0.000 | 0.022 ± 0.000 | - | - |
| small | `qr` | f64 | 1 | `4x4` | - | 0.004 ± 0.000 | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `qr` | f64 | 1 | `8x8` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `16x16,rhs=1` | - | 0.006 ± 0.000 | 0.005 ± 0.000 | 0.013 ± 0.000 | 0.008 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `16x16,rhs=4` | - | 0.006 ± 0.000 | 0.005 ± 0.000 | 0.013 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `2x2,rhs=1` | - | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.011 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `2x2,rhs=4` | - | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.011 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `32x32,rhs=1` | - | 0.009 ± 0.000 | 0.008 ± 0.000 | 0.018 ± 0.000 | 0.010 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `32x32,rhs=4` | - | 0.010 ± 0.000 | 0.008 ± 0.000 | 0.019 ± 0.000 | 0.012 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `4x4,rhs=1` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.011 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `4x4,rhs=4` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.011 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `8x8,rhs=1` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.011 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `8x8,rhs=4` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.012 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `svd` | f64 | 1 | `16x16` | - | 0.035 ± 0.000 | 0.034 ± 0.000 | 0.044 ± 0.000 | 0.048 ± 0.000 | - | - |
| small | `svd` | f64 | 1 | `2x2` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.010 ± 0.000 | - | - |
| small | `svd` | f64 | 1 | `32x32` | - | 0.130 ± 0.000 | 0.129 ± 0.000 | 0.139 ± 0.000 | 0.133 ± 0.000 | - | - |
| small | `svd` | f64 | 1 | `4x4` | - | 0.007 ± 0.000 | 0.006 ± 0.000 | 0.009 ± 0.000 | 0.012 ± 0.000 | - | - |
| small | `svd` | f64 | 1 | `8x8` | - | 0.013 ± 0.000 | 0.012 ± 0.000 | 0.017 ± 0.000 | 0.019 ± 0.000 | - | - |

### Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`16x16xbatch16 (native batch layout)`): `tenferro-eager` is 19.6x faster than the slowest successful cell (`jax-cpu`, 0.098 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`16x16xbatch16 (native batch layout)`): `tenferro-trace` is 17.7x faster than the slowest successful cell (`jax-cpu`, 0.098 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch1024 (native batch layout)`): `tenferro-eager` is 30.2x faster than the slowest successful cell (`jax-cpu`, 0.098 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch1024 (native batch layout)`): `tenferro-trace` is 26.9x faster than the slowest successful cell (`jax-cpu`, 0.098 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch16 (native batch layout)`): `tenferro-eager` is 56.7x faster than the slowest successful cell (`jax-cpu`, 0.094 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch16 (native batch layout)`): `tenferro-trace` is 39.0x faster than the slowest successful cell (`jax-cpu`, 0.094 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch256 (native batch layout)`): `tenferro-eager` is 45.8x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch256 (native batch layout)`): `tenferro-trace` is 34.4x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch64 (native batch layout)`): `tenferro-eager` is 52.6x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch64 (native batch layout)`): `tenferro-trace` is 37.3x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch16 (native batch layout)`): `tenferro-eager` is 48.2x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch16 (native batch layout)`): `tenferro-trace` is 34.8x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch256 (native batch layout)`): `tenferro-eager` is 15.4x faster than the slowest successful cell (`jax-cpu`, 0.098 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch256 (native batch layout)`): `tenferro-trace` is 14.9x faster than the slowest successful cell (`jax-cpu`, 0.098 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch64 (native batch layout)`): `tenferro-eager` is 33.2x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch64 (native batch layout)`): `tenferro-trace` is 26.8x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`8x8xbatch16 (native batch layout)`): `tenferro-eager` is 28.1x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`8x8xbatch16 (native batch layout)`): `tenferro-trace` is 23.0x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`8x8xbatch64 (native batch layout)`): `tenferro-eager` is 11.0x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`8x8xbatch64 (native batch layout)`): `tenferro-trace` is 10.5x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=1, shape=`8x8xbatch1024 (native batch layout)`): `tenferro-eager` is 11.4x faster than the slowest successful cell (`pytorch-cpu`, 4.666 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=1, shape=`8x8xbatch1024 (native batch layout)`): `tenferro-trace` is 12.5x faster than the slowest successful cell (`pytorch-cpu`, 4.666 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=1, shape=`8x8xbatch16 (native batch layout)`): `jax-cpu` is 10.1x faster than the slowest successful cell (`pytorch-cpu`, 0.141 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=1, shape=`8x8xbatch16 (native batch layout)`): `tenferro-trace` is 10.4x faster than the slowest successful cell (`pytorch-cpu`, 0.141 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=1, shape=`8x8xbatch256 (native batch layout)`): `tenferro-eager` is 11.1x faster than the slowest successful cell (`pytorch-cpu`, 1.250 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=1, shape=`8x8xbatch256 (native batch layout)`): `tenferro-trace` is 12.8x faster than the slowest successful cell (`pytorch-cpu`, 1.250 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=1, shape=`8x8xbatch64 (native batch layout)`): `tenferro-trace` is 11.8x faster than the slowest successful cell (`pytorch-cpu`, 0.360 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`16x16`): `tenferro-eager` is 47.4x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`16x16`): `tenferro-trace` is 17.5x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`2x2`): `tenferro-eager` is 50.7x faster than the slowest successful cell (`jax-cpu`, 0.093 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`2x2`): `tenferro-trace` is 17.8x faster than the slowest successful cell (`jax-cpu`, 0.093 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`32x32`): `tenferro-eager` is 33.9x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`32x32`): `tenferro-trace` is 15.3x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`4x4`): `pytorch-cpu` is 10.1x faster than the slowest successful cell (`jax-cpu`, 0.094 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`4x4`): `tenferro-eager` is 52.6x faster than the slowest successful cell (`jax-cpu`, 0.094 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`4x4`): `tenferro-trace` is 17.7x faster than the slowest successful cell (`jax-cpu`, 0.094 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`8x8`): `tenferro-eager` is 49.1x faster than the slowest successful cell (`jax-cpu`, 0.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`8x8`): `tenferro-trace` is 17.6x faster than the slowest successful cell (`jax-cpu`, 0.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=1, shape=`16x16`): `jax-cpu` is 10.3x faster than the slowest successful cell (`pytorch-cpu`, 0.141 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 13.8x faster than the slowest successful cell (`pytorch-cpu`, 0.126 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=1, shape=`4x4`): `jax-cpu` is 13.3x faster than the slowest successful cell (`pytorch-cpu`, 0.126 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 11.2x faster than the slowest successful cell (`pytorch-cpu`, 0.101 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=1, shape=`4x4`): `jax-cpu` is 10.1x faster than the slowest successful cell (`pytorch-cpu`, 0.101 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 10.3x faster than the slowest successful cell (`pytorch-cpu`, 0.091 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 10.9x faster than the slowest successful cell (`pytorch-cpu`, 0.093 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`16x16,rhs=1`): `jax-cpu` is 18.5x faster than the slowest successful cell (`pytorch-cpu`, 0.219 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`16x16,rhs=1`): `tenferro-trace` is 12.9x faster than the slowest successful cell (`pytorch-cpu`, 0.219 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`2x2,rhs=1`): `jax-cpu` is 23.7x faster than the slowest successful cell (`pytorch-cpu`, 0.213 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`2x2,rhs=1`): `tenferro-trace` is 15.4x faster than the slowest successful cell (`pytorch-cpu`, 0.213 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`32x32,rhs=1`): `jax-cpu` is 18.4x faster than the slowest successful cell (`pytorch-cpu`, 0.231 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`4x4,rhs=1`): `jax-cpu` is 23.5x faster than the slowest successful cell (`pytorch-cpu`, 0.213 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`4x4,rhs=1`): `tenferro-trace` is 15.8x faster than the slowest successful cell (`pytorch-cpu`, 0.213 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`8x8,rhs=1`): `jax-cpu` is 21.8x faster than the slowest successful cell (`pytorch-cpu`, 0.214 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`8x8,rhs=1`): `tenferro-trace` is 14.3x faster than the slowest successful cell (`pytorch-cpu`, 0.214 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_jvp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 12.9x faster than the slowest successful cell (`pytorch-cpu`, 0.118 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_jvp` (f64, threads=1, shape=`4x4`): `jax-cpu` is 10.9x faster than the slowest successful cell (`pytorch-cpu`, 0.121 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

### Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

No cell exceeded the conservative physical bound by more than 10x.

## Threads: 4

Source report: `data/results/evo2-zen5-16c/cpu/einsum/20261223_183818/cpu_ops_report.md`.


- Suite: `cpu/cpu_ops`
- Target profile: `evo2-zen5-16c`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/evo2-zen5-16c/cpu/einsum/20261223_183818/run.yaml`
- Timestamp: `2026-12-23T09:38:18.473942+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one CPU ops run under `data/results/evo2-zen5-16c/cpu/einsum/20261223_183818`.

- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

### CPU Information

- Model: `AMD RYZEN AI MAX+ 395 w/ Radeon 8060S`
- Vendor: `AuthenticAMD`
- Logical CPUs: `16`
- Sockets: `1`
- Cores per socket: `16`
- Threads per core: `1`
- NUMA nodes: `1`
- Transparent huge pages: `madvise (always [madvise] never)`
- Transparent huge page defrag: `madvise (always defer defer+madvise [madvise] never)`
- Python platform: `Linux-7.0.0-44-generic-x86_64-with-glibc2.39`
- L3 domains (shared CPUs): `0-7; 8-15`
- CPU boost: `disabled`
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

- PyTorch: BLAS provider `mkl`, version `2.12.0+cpu`, BLAS_INFO `mkl`, LAPACK_INFO `mkl`
  - linked BLAS/LAPACK libs: `/home/shinaoka/work/tenferro-bench-weekly/checkout/.venv/lib/python3.12/site-packages/torch/lib/libgomp.so.1`
- JAX: dot backend `xla_cpu`, version `0.10.1`, jaxlib `0.10.1`, default backend `cpu`, LAPACK provider `none_detected`


- CSV: `data/results/evo2-zen5-16c/cpu/einsum/20261223_183818/cpu_ops_t4_20261223_183818.csv`

### CPU Benchmark Items

Small rows use time/memory-bounded batches, normalized per operation. Tenferro eager/trace share a CPU execution scope outside timing. Eager primal and backward rows reuse a borrowed session entered before sampling. A backward row times the forward pass plus `EagerTensor::backward` run through that session's engine, one operation per sample; its gradients are checked against scalar references before timing, and accumulated gradients are cleared after every sample, outside timing. Raw JSONL records contain batch durations and operation counts.

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| batched | `batched_eigh` | f64 | 4 | `16x16xbatch1024 (native batch layout)` | - | 4.766 ± 0.012 | 4.810 ± 0.012 | 17.989 ± 0.019 | 6.436 ± 5.414 | - | - |
| batched | `batched_eigh` | f64 | 4 | `16x16xbatch16 (native batch layout)` | - | 0.080 ± 0.000 | 0.079 ± 0.000 | 0.272 ± 0.000 | 0.244 ± 0.004 | - | - |
| batched | `batched_eigh` | f64 | 4 | `16x16xbatch256 (native batch layout)` | - | 1.185 ± 0.001 | 1.186 ± 0.002 | 4.531 ± 0.004 | 2.673 ± 0.354 | - | - |
| batched | `batched_eigh` | f64 | 4 | `16x16xbatch64 (native batch layout)` | - | 0.300 ± 0.000 | 0.298 ± 0.001 | 1.117 ± 0.002 | 0.456 ± 0.010 | - | - |
| batched | `batched_eigh` | f64 | 4 | `2x2xbatch1024 (native batch layout)` | - | 0.393 ± 0.000 | 0.392 ± 0.000 | 0.336 ± 0.002 | 0.287 ± 0.001 | - | - |
| batched | `batched_eigh` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.010 ± 0.000 | 0.009 ± 0.000 | 0.011 ± 0.000 | 0.011 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 4 | `2x2xbatch256 (native batch layout)` | - | 0.102 ± 0.000 | 0.100 ± 0.000 | 0.088 ± 0.000 | 0.076 ± 0.001 | - | - |
| batched | `batched_eigh` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.029 ± 0.000 | 0.028 ± 0.000 | 0.026 ± 0.000 | 0.021 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 4 | `4x4xbatch1024 (native batch layout)` | - | 0.460 ± 0.000 | 0.454 ± 0.000 | 1.731 ± 0.001 | 1.152 ± 0.011 | - | - |
| batched | `batched_eigh` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.031 ± 0.000 | 0.030 ± 0.000 | 0.033 ± 0.000 | 0.035 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 4 | `4x4xbatch256 (native batch layout)` | - | 0.449 ± 0.001 | 0.447 ± 0.001 | 0.440 ± 0.000 | 0.444 ± 0.003 | - | - |
| batched | `batched_eigh` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.117 ± 0.000 | 0.114 ± 0.000 | 0.114 ± 0.000 | 0.114 ± 0.001 | - | - |
| batched | `batched_eigh` | f64 | 4 | `8x8xbatch1024 (native batch layout)` | - | 1.329 ± 0.003 | 1.324 ± 0.001 | 5.238 ± 0.006 | 2.522 ± 0.351 | - | - |
| batched | `batched_eigh` | f64 | 4 | `8x8xbatch16 (native batch layout)` | - | 0.083 ± 0.000 | 0.083 ± 0.000 | 0.087 ± 0.000 | 0.097 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 4 | `8x8xbatch256 (native batch layout)` | - | 0.336 ± 0.000 | 0.335 ± 0.000 | 1.318 ± 0.002 | 0.562 ± 0.006 | - | - |
| batched | `batched_eigh` | f64 | 4 | `8x8xbatch64 (native batch layout)` | - | 0.090 ± 0.000 | 0.089 ± 0.000 | 0.332 ± 0.000 | 0.373 ± 0.000 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `16x16xbatch1024 (native batch layout)` | - | 0.059 ± 0.000 | 0.058 ± 0.000 | 0.205 ± 0.004 | 0.831 ± 0.019 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `16x16xbatch16 (native batch layout)` | - | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.014 ± 0.000 | 0.097 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `16x16xbatch256 (native batch layout)` | - | 0.019 ± 0.000 | 0.018 ± 0.000 | 0.055 ± 0.001 | 0.165 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `16x16xbatch64 (native batch layout)` | - | 0.009 ± 0.000 | 0.010 ± 0.000 | 0.023 ± 0.000 | 0.101 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `2x2xbatch1024 (native batch layout)` | - | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.029 ± 0.001 | 0.097 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.010 ± 0.000 | 0.093 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `2x2xbatch256 (native batch layout)` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.015 ± 0.000 | 0.096 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.011 ± 0.000 | 0.095 ± 0.000 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `4x4xbatch1024 (native batch layout)` | - | 0.011 ± 0.000 | 0.011 ± 0.000 | 0.043 ± 0.000 | 0.181 ± 0.000 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.011 ± 0.000 | 0.096 ± 0.000 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `4x4xbatch256 (native batch layout)` | - | 0.007 ± 0.000 | 0.007 ± 0.000 | 0.035 ± 0.001 | 0.097 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.016 ± 0.000 | 0.096 ± 0.000 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `8x8xbatch1024 (native batch layout)` | - | 0.034 ± 0.000 | 0.034 ± 0.000 | 0.051 ± 0.001 | 0.291 ± 0.000 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `8x8xbatch16 (native batch layout)` | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.011 ± 0.000 | 0.097 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `8x8xbatch256 (native batch layout)` | - | 0.013 ± 0.000 | 0.013 ± 0.000 | 0.022 ± 0.000 | 0.103 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `8x8xbatch64 (native batch layout)` | - | 0.007 ± 0.000 | 0.008 ± 0.000 | 0.014 ± 0.000 | 0.096 ± 0.001 | - | - |
| batched | `batched_qr` | f64 | 4 | `16x16xbatch1024 (native batch layout)` | - | 1.112 ± 0.006 | 1.114 ± 0.003 | 3.684 ± 0.031 | 2.213 ± 0.687 | - | - |
| batched | `batched_qr` | f64 | 4 | `16x16xbatch16 (native batch layout)` | - | 0.025 ± 0.000 | 0.024 ± 0.000 | 0.064 ± 0.000 | 0.091 ± 0.002 | - | - |
| batched | `batched_qr` | f64 | 4 | `16x16xbatch256 (native batch layout)` | - | 0.286 ± 0.001 | 0.283 ± 0.000 | 0.933 ± 0.004 | 0.714 ± 0.059 | - | - |
| batched | `batched_qr` | f64 | 4 | `16x16xbatch64 (native batch layout)` | - | 0.077 ± 0.000 | 0.076 ± 0.000 | 0.241 ± 0.001 | 0.242 ± 0.004 | - | - |
| batched | `batched_qr` | f64 | 4 | `2x2xbatch1024 (native batch layout)` | - | 0.228 ± 0.001 | 0.226 ± 0.000 | 0.138 ± 0.000 | 0.220 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.008 ± 0.000 | 0.007 ± 0.000 | 0.007 ± 0.000 | 0.010 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 4 | `2x2xbatch256 (native batch layout)` | - | 0.060 ± 0.000 | 0.059 ± 0.000 | 0.038 ± 0.000 | 0.059 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.018 ± 0.000 | 0.017 ± 0.000 | 0.013 ± 0.000 | 0.021 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 4 | `4x4xbatch1024 (native batch layout)` | - | 0.154 ± 0.000 | 0.151 ± 0.001 | 0.417 ± 0.001 | 0.645 ± 0.001 | - | - |
| batched | `batched_qr` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.013 ± 0.000 | 0.012 ± 0.000 | 0.011 ± 0.000 | 0.017 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 4 | `4x4xbatch256 (native batch layout)` | - | 0.141 ± 0.000 | 0.140 ± 0.000 | 0.109 ± 0.000 | 0.164 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.038 ± 0.000 | 0.038 ± 0.000 | 0.031 ± 0.000 | 0.044 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 4 | `8x8xbatch1024 (native batch layout)` | - | 0.399 ± 0.001 | 0.398 ± 0.001 | 1.079 ± 0.003 | 0.805 ± 0.039 | - | - |
| batched | `batched_qr` | f64 | 4 | `8x8xbatch16 (native batch layout)` | - | 0.028 ± 0.000 | 0.027 ± 0.000 | 0.022 ± 0.000 | 0.033 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 4 | `8x8xbatch256 (native batch layout)` | - | 0.105 ± 0.000 | 0.104 ± 0.000 | 0.281 ± 0.001 | 0.456 ± 0.001 | - | - |
| batched | `batched_qr` | f64 | 4 | `8x8xbatch64 (native batch layout)` | - | 0.099 ± 0.000 | 0.097 ± 0.001 | 0.074 ± 0.000 | 0.118 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 4 | `16x16xbatch1024 (native batch layout),rhs=1` | - | 0.413 ± 0.006 | 0.443 ± 0.002 | 0.587 ± 0.003 | 1.358 ± 0.237 | - | - |
| batched | `batched_solve` | f64 | 4 | `16x16xbatch16 (native batch layout),rhs=1` | - | 0.031 ± 0.000 | 0.028 ± 0.000 | 0.024 ± 0.000 | 0.039 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 4 | `16x16xbatch256 (native batch layout),rhs=1` | - | 0.111 ± 0.001 | 0.113 ± 0.000 | 0.166 ± 0.000 | 0.371 ± 0.005 | - | - |
| batched | `batched_solve` | f64 | 4 | `16x16xbatch64 (native batch layout),rhs=1` | - | 0.035 ± 0.000 | 0.034 ± 0.000 | 0.055 ± 0.000 | 0.131 ± 0.003 | - | - |
| batched | `batched_solve` | f64 | 4 | `2x2xbatch1024 (native batch layout),rhs=1` | - | 0.149 ± 0.000 | 0.113 ± 0.000 | 0.056 ± 0.000 | 0.221 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 4 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.007 ± 0.000 | 0.006 ± 0.000 | 0.014 ± 0.000 | 0.010 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 4 | `2x2xbatch256 (native batch layout),rhs=1` | - | 0.041 ± 0.000 | 0.032 ± 0.000 | 0.025 ± 0.000 | 0.060 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 4 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.014 ± 0.000 | 0.011 ± 0.000 | 0.017 ± 0.000 | 0.016 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 4 | `4x4xbatch1024 (native batch layout),rhs=1` | - | 0.065 ± 0.000 | 0.078 ± 0.000 | 0.080 ± 0.000 | 0.321 ± 0.001 | - | - |
| batched | `batched_solve` | f64 | 4 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.009 ± 0.000 | 0.007 ± 0.000 | 0.015 ± 0.000 | 0.013 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 4 | `4x4xbatch256 (native batch layout),rhs=1` | - | 0.058 ± 0.000 | 0.049 ± 0.000 | 0.030 ± 0.000 | 0.086 ± 0.001 | - | - |
| batched | `batched_solve` | f64 | 4 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.018 ± 0.000 | 0.015 ± 0.000 | 0.018 ± 0.000 | 0.026 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 4 | `8x8xbatch1024 (native batch layout),rhs=1` | - | 0.156 ± 0.001 | 0.169 ± 0.002 | 0.225 ± 0.000 | 0.613 ± 0.013 | - | - |
| batched | `batched_solve` | f64 | 4 | `8x8xbatch16 (native batch layout),rhs=1` | - | 0.014 ± 0.000 | 0.012 ± 0.000 | 0.017 ± 0.000 | 0.014 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 4 | `8x8xbatch256 (native batch layout),rhs=1` | - | 0.046 ± 0.001 | 0.045 ± 0.000 | 0.072 ± 0.000 | 0.169 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 4 | `8x8xbatch64 (native batch layout),rhs=1` | - | 0.041 ± 0.000 | 0.036 ± 0.000 | 0.028 ± 0.000 | 0.048 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 4 | `16x16xbatch1024 (native batch layout)` | - | 8.378 ± 0.015 | 8.262 ± 0.008 | 39.932 ± 0.033 | 10.252 ± 9.809 | - | - |
| batched | `batched_svd` | f64 | 4 | `16x16xbatch16 (native batch layout)` | - | 0.134 ± 0.000 | 0.133 ± 0.000 | 0.613 ± 0.001 | 0.236 ± 0.003 | - | - |
| batched | `batched_svd` | f64 | 4 | `16x16xbatch256 (native batch layout)` | - | 2.077 ± 0.003 | 2.064 ± 0.003 | 10.020 ± 0.010 | 5.078 ± 0.021 | - | - |
| batched | `batched_svd` | f64 | 4 | `16x16xbatch64 (native batch layout)` | - | 0.521 ± 0.000 | 0.520 ± 0.000 | 2.495 ± 0.003 | 0.719 ± 0.007 | - | - |
| batched | `batched_svd` | f64 | 4 | `2x2xbatch1024 (native batch layout)` | - | 0.898 ± 0.003 | 0.897 ± 0.004 | 0.894 ± 0.003 | 1.031 ± 0.003 | - | - |
| batched | `batched_svd` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.019 ± 0.000 | 0.017 ± 0.000 | 0.020 ± 0.000 | 0.025 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 4 | `2x2xbatch256 (native batch layout)` | - | 0.227 ± 0.000 | 0.225 ± 0.000 | 0.229 ± 0.000 | 0.260 ± 0.001 | - | - |
| batched | `batched_svd` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.061 ± 0.000 | 0.059 ± 0.000 | 0.062 ± 0.000 | 0.074 ± 0.001 | - | - |
| batched | `batched_svd` | f64 | 4 | `4x4xbatch1024 (native batch layout)` | - | 0.742 ± 0.001 | 0.740 ± 0.001 | 3.583 ± 0.003 | 1.105 ± 0.005 | - | - |
| batched | `batched_svd` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.049 ± 0.000 | 0.048 ± 0.000 | 0.062 ± 0.000 | 0.061 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 4 | `4x4xbatch256 (native batch layout)` | - | 0.731 ± 0.001 | 0.732 ± 0.002 | 0.901 ± 0.001 | 0.842 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.187 ± 0.000 | 0.185 ± 0.000 | 0.229 ± 0.000 | 0.214 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 4 | `8x8xbatch1024 (native batch layout)` | - | 2.273 ± 0.002 | 2.278 ± 0.003 | 12.219 ± 0.016 | 5.444 ± 2.586 | - | - |
| batched | `batched_svd` | f64 | 4 | `8x8xbatch16 (native batch layout)` | - | 0.144 ± 0.000 | 0.142 ± 0.000 | 0.195 ± 0.000 | 0.172 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 4 | `8x8xbatch256 (native batch layout)` | - | 0.575 ± 0.001 | 0.573 ± 0.001 | 3.065 ± 0.002 | 0.753 ± 0.005 | - | - |
| batched | `batched_svd` | f64 | 4 | `8x8xbatch64 (native batch layout)` | - | 0.150 ± 0.000 | 0.149 ± 0.000 | 0.768 ± 0.001 | 0.467 ± 0.006 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `16x16xbatch1024 (native batch layout)` | - | 0.314 ± 0.002 | 0.208 ± 0.001 | 6.528 ± 0.038 | 1.990 ± 0.036 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `16x16xbatch16 (native batch layout)` | - | 0.035 ± 0.000 | 0.023 ± 0.000 | 0.169 ± 0.001 | 0.034 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `16x16xbatch256 (native batch layout)` | - | 0.105 ± 0.001 | 0.068 ± 0.000 | 1.663 ± 0.011 | 0.490 ± 0.008 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `16x16xbatch64 (native batch layout)` | - | 0.052 ± 0.001 | 0.033 ± 0.000 | 0.459 ± 0.001 | 0.124 ± 0.002 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `2x2xbatch1024 (native batch layout)` | - | 0.025 ± 0.000 | 0.015 ± 0.000 | 0.126 ± 0.000 | 0.016 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.018 ± 0.000 | 0.009 ± 0.000 | 0.068 ± 0.000 | 0.008 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `2x2xbatch256 (native batch layout)` | - | 0.020 ± 0.000 | 0.010 ± 0.000 | 0.082 ± 0.000 | 0.014 ± 0.002 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.019 ± 0.000 | 0.009 ± 0.000 | 0.071 ± 0.000 | 0.010 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `4x4xbatch1024 (native batch layout)` | - | 0.059 ± 0.001 | 0.039 ± 0.000 | 0.173 ± 0.002 | 0.529 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.019 ± 0.000 | 0.010 ± 0.000 | 0.072 ± 0.000 | 0.013 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `4x4xbatch256 (native batch layout)` | - | 0.035 ± 0.000 | 0.026 ± 0.000 | 0.143 ± 0.000 | 0.135 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.023 ± 0.000 | 0.013 ± 0.000 | 0.087 ± 0.000 | 0.037 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `8x8xbatch1024 (native batch layout)` | - | 0.149 ± 0.002 | 0.116 ± 0.000 | 4.584 ± 0.030 | 0.846 ± 0.020 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `8x8xbatch16 (native batch layout)` | - | 0.025 ± 0.000 | 0.015 ± 0.000 | 0.143 ± 0.000 | 0.016 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `8x8xbatch256 (native batch layout)` | - | 0.063 ± 0.000 | 0.045 ± 0.000 | 1.263 ± 0.005 | 0.211 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `8x8xbatch64 (native batch layout)` | - | 0.038 ± 0.001 | 0.026 ± 0.000 | 0.357 ± 0.001 | 0.057 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `16x16xbatch1024 (native batch layout),rhs=1` | - | 0.702 ± 0.002 | 1.742 ± 0.012 | 1.132 ± 0.015 | 2.501 ± 0.194 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `16x16xbatch16 (native batch layout),rhs=1` | - | 0.060 ± 0.001 | 0.111 ± 0.000 | 0.082 ± 0.000 | 0.063 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `16x16xbatch256 (native batch layout),rhs=1` | - | 0.202 ± 0.003 | 0.464 ± 0.003 | 0.373 ± 0.001 | 0.692 ± 0.018 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `16x16xbatch64 (native batch layout),rhs=1` | - | 0.101 ± 0.002 | 0.189 ± 0.001 | 0.172 ± 0.001 | 0.215 ± 0.006 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `2x2xbatch1024 (native batch layout),rhs=1` | - | 0.270 ± 0.003 | 0.526 ± 0.002 | 0.135 ± 0.000 | 0.454 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.029 ± 0.000 | 0.030 ± 0.000 | 0.051 ± 0.000 | 0.018 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `2x2xbatch256 (native batch layout),rhs=1` | - | 0.087 ± 0.001 | 0.148 ± 0.000 | 0.072 ± 0.000 | 0.120 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.040 ± 0.001 | 0.054 ± 0.000 | 0.056 ± 0.000 | 0.036 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `4x4xbatch1024 (native batch layout),rhs=1` | - | 0.238 ± 0.001 | 0.431 ± 0.028 | 0.215 ± 0.001 | 0.652 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.030 ± 0.001 | 0.034 ± 0.000 | 0.053 ± 0.000 | 0.016 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `4x4xbatch256 (native batch layout),rhs=1` | - | 0.108 ± 0.001 | 0.207 ± 0.000 | 0.092 ± 0.000 | 0.171 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.046 ± 0.001 | 0.069 ± 0.000 | 0.061 ± 0.000 | 0.050 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `8x8xbatch1024 (native batch layout),rhs=1` | - | 0.285 ± 0.003 | 0.667 ± 0.010 | 0.556 ± 0.001 | 1.150 ± 0.032 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `8x8xbatch16 (native batch layout),rhs=1` | - | 0.038 ± 0.001 | 0.054 ± 0.000 | 0.061 ± 0.000 | 0.027 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `8x8xbatch256 (native batch layout),rhs=1` | - | 0.141 ± 0.001 | 0.276 ± 0.002 | 0.222 ± 0.001 | 0.305 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `8x8xbatch64 (native batch layout),rhs=1` | - | 0.077 ± 0.001 | 0.150 ± 0.000 | 0.094 ± 0.000 | 0.086 ± 0.001 | - | - |
| large | `eigh` | f64 | 4 | `1024x1024` | - | 31.682 ± 0.051 | 31.807 ± 0.048 | 83.190 ± 0.520 | 98.328 ± 1.066 | - | - |
| large | `eigh` | f64 | 4 | `128x128` | - | 1.173 ± 0.002 | 1.166 ± 0.002 | 0.718 ± 0.003 | 1.175 ± 0.009 | - | - |
| large | `eigh` | f64 | 4 | `256x256` | - | 3.683 ± 0.035 | 3.779 ± 0.163 | 3.104 ± 0.012 | 4.791 ± 0.075 | - | - |
| large | `eigh` | f64 | 4 | `512x512` | - | 5.747 ± 0.010 | 5.744 ± 0.018 | 13.976 ± 0.037 | 24.292 ± 0.710 | - | - |
| large | `eigh` | f64 | 4 | `64x64` | - | 0.257 ± 0.001 | 0.254 ± 0.001 | 0.191 ± 0.000 | 0.293 ± 0.000 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `1024x1024` | - | 84.218 ± 0.337 | 73.812 ± 0.897 | 150.492 ± 2.333 | 125.942 ± 0.376 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `256x256` | - | 8.241 ± 0.035 | 6.162 ± 0.238 | 4.064 ± 0.024 | 5.114 ± 0.062 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `512x512` | - | 13.761 ± 0.110 | 14.417 ± 0.044 | 22.426 ± 0.037 | 26.083 ± 0.163 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `1024x1024` | - | 47.817 ± 0.140 | 72.666 ± 0.552 | 104.826 ± 2.218 | 127.829 ± 2.279 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `256x256` | - | 4.319 ± 0.054 | 6.357 ± 0.036 | 3.523 ± 0.011 | 5.193 ± 0.062 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `512x512` | - | 7.956 ± 0.041 | 14.371 ± 0.013 | 18.047 ± 0.063 | 26.563 ± 0.129 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 4 | `1024x1024` | - | 80.318 ± 0.121 | 43.622 ± 0.143 | 201.075 ± 2.907 | 63.170 ± 1.440 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 4 | `256x256` | - | 2.307 ± 0.030 | 1.493 ± 0.008 | 3.723 ± 0.060 | 1.319 ± 0.025 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 4 | `512x512` | - | 12.267 ± 0.040 | 7.272 ± 0.019 | 29.976 ± 0.824 | 9.512 ± 0.427 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 4 | `1024x1024` | - | 79.956 ± 1.551 | 48.568 ± 0.076 | 84.677 ± 2.131 | 60.297 ± 0.909 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 4 | `256x256` | - | 1.947 ± 0.008 | 1.575 ± 0.008 | 1.809 ± 0.015 | 1.438 ± 0.209 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 4 | `512x512` | - | 11.139 ± 0.032 | 8.205 ± 0.019 | 12.567 ± 0.050 | 9.163 ± 0.292 | - | - |
| large | `grad_sum_matmul` | f64 | 4 | `1024x1024` | - | 6.249 ± 0.015 | 6.252 ± 0.013 | 18.831 ± 0.023 | 13.457 ± 0.103 | - | - |
| large | `grad_sum_matmul` | f64 | 4 | `128x128` | - | 0.023 ± 0.000 | 0.023 ± 0.000 | 0.051 ± 0.000 | 0.064 ± 0.003 | - | - |
| large | `grad_sum_matmul` | f64 | 4 | `256x256` | - | 0.114 ± 0.000 | 0.112 ± 0.001 | 0.272 ± 0.001 | 0.296 ± 0.007 | - | - |
| large | `grad_sum_matmul` | f64 | 4 | `512x512` | - | 0.808 ± 0.002 | 0.809 ± 0.002 | 3.168 ± 0.009 | 1.831 ± 0.063 | - | - |
| large | `grad_sum_matmul` | f64 | 4 | `64x64` | - | 0.009 ± 0.000 | 0.009 ± 0.000 | 0.016 ± 0.000 | 0.021 ± 0.001 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 4 | `1024x1024` | - | 22.895 ± 0.041 | 20.862 ± 0.024 | 51.986 ± 0.099 | 40.093 ± 0.322 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 4 | `128x128` | - | 0.087 ± 0.001 | 0.066 ± 0.000 | 0.174 ± 0.000 | 0.149 ± 0.003 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 4 | `256x256` | - | 0.388 ± 0.002 | 0.352 ± 0.001 | 0.850 ± 0.003 | 0.739 ± 0.008 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 4 | `512x512` | - | 2.767 ± 0.008 | 2.748 ± 0.007 | 8.117 ± 0.020 | 5.452 ± 0.102 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 4 | `64x64` | - | 0.038 ± 0.001 | 0.026 ± 0.000 | 0.064 ± 0.001 | 0.052 ± 0.001 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 4 | `1024x1024` | - | 127.729 ± 0.189 | 72.402 ± 0.082 | 121.499 ± 1.827 | 104.882 ± 0.826 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 4 | `256x256` | - | 3.119 ± 0.018 | 2.321 ± 0.010 | 2.812 ± 0.019 | 2.722 ± 0.093 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 4 | `512x512` | - | 19.010 ± 0.154 | 12.736 ± 0.014 | 20.132 ± 0.321 | 17.663 ± 0.150 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 4 | `1024x1024` | - | 100.227 ± 0.105 | 72.515 ± 0.101 | 125.325 ± 2.234 | 104.451 ± 0.621 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 4 | `256x256` | - | 2.315 ± 0.005 | 2.312 ± 0.005 | 3.039 ± 0.024 | 2.850 ± 0.075 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 4 | `512x512` | - | 14.803 ± 0.019 | 12.393 ± 0.031 | 22.546 ± 0.087 | 19.045 ± 0.297 | - | - |
| large | `grad_sum_solve_backward` | f64 | 4 | `1024x1024,rhs=1` | - | 4.225 ± 0.090 | 12.163 ± 0.017 | 9.371 ± 0.039 | 8.154 ± 0.850 | - | - |
| large | `grad_sum_solve_backward` | f64 | 4 | `128x128,rhs=1` | - | 0.097 ± 0.003 | 0.212 ± 0.000 | 0.170 ± 0.001 | 0.127 ± 0.002 | - | - |
| large | `grad_sum_solve_backward` | f64 | 4 | `256x256,rhs=1` | - | 0.262 ± 0.004 | 0.649 ± 0.003 | 0.353 ± 0.003 | 0.448 ± 0.019 | - | - |
| large | `grad_sum_solve_backward` | f64 | 4 | `512x512,rhs=1` | - | 0.899 ± 0.116 | 2.504 ± 0.011 | 1.889 ± 0.013 | 2.689 ± 0.074 | - | - |
| large | `grad_sum_solve_backward` | f64 | 4 | `64x64,rhs=1` | - | 0.051 ± 0.001 | 0.086 ± 0.000 | 0.073 ± 0.000 | 0.042 ± 0.001 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 4 | `1024x1024,rhs=1` | - | 8.665 ± 0.032 | 8.189 ± 0.012 | 8.943 ± 2.090 | 7.699 ± 0.018 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 4 | `256x256,rhs=1` | - | 0.475 ± 0.003 | 0.439 ± 0.001 | 0.529 ± 0.015 | 0.519 ± 0.078 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 4 | `512x512,rhs=1` | - | 1.756 ± 0.014 | 1.678 ± 0.035 | 1.925 ± 0.025 | 1.785 ± 0.031 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 4 | `1024x1024,rhs=1` | - | 4.071 ± 0.016 | 7.875 ± 0.010 | 17.032 ± 0.035 | 7.482 ± 0.023 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 4 | `256x256,rhs=1` | - | 0.256 ± 0.003 | 0.433 ± 0.001 | 0.592 ± 0.018 | 0.394 ± 0.122 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 4 | `512x512,rhs=1` | - | 0.903 ± 0.004 | 1.658 ± 0.006 | 2.882 ± 0.023 | 1.802 ± 0.056 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 4 | `1024x1024` | - | 149.266 ± 0.318 | 225.076 ± 0.874 | 285.019 ± 2.589 | 344.397 ± 5.569 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 4 | `128x128` | - | 1.870 ± 0.005 | 2.738 ± 0.009 | 2.179 ± 0.005 | 2.236 ± 0.012 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 4 | `256x256` | - | 9.066 ± 0.017 | 13.774 ± 0.052 | 10.169 ± 0.014 | 10.318 ± 0.101 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 4 | `512x512` | - | 26.272 ± 0.036 | 40.959 ± 0.059 | 62.750 ± 0.750 | 76.254 ± 1.833 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 4 | `64x64` | - | 0.502 ± 0.004 | 0.691 ± 0.001 | 0.535 ± 0.002 | 0.500 ± 0.005 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `1024x1024` | - | 294.717 ± 0.697 | 211.362 ± 2.212 | 324.073 ± 2.193 | 344.561 ± 7.389 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `256x256` | - | 17.978 ± 0.067 | 13.817 ± 0.032 | 10.926 ± 0.023 | 10.296 ± 0.107 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `512x512` | - | 51.569 ± 0.152 | 41.152 ± 0.044 | 65.556 ± 0.095 | 77.037 ± 0.898 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `1024x1024` | - | 149.175 ± 0.271 | 224.381 ± 0.761 | 278.278 ± 2.172 | 352.313 ± 9.403 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `256x256` | - | 9.122 ± 0.033 | 13.767 ± 0.033 | 10.274 ± 0.021 | 10.269 ± 0.138 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `512x512` | - | 26.256 ± 0.031 | 40.893 ± 0.028 | 71.396 ± 3.959 | 76.731 ± 1.727 | - | - |
| large | `matmul` | f64 | 4 | `1024x1024` | - | 6.209 ± 0.010 | 6.219 ± 0.011 | 17.668 ± 0.113 | 13.180 ± 0.449 | - | - |
| large | `matmul` | f64 | 4 | `128x128` | - | 0.019 ± 0.000 | 0.020 ± 0.000 | 0.056 ± 0.001 | 0.058 ± 0.009 | - | - |
| large | `matmul` | f64 | 4 | `256x256` | - | 0.104 ± 0.000 | 0.105 ± 0.000 | 0.282 ± 0.002 | 0.277 ± 0.031 | - | - |
| large | `matmul` | f64 | 4 | `512x512` | - | 0.791 ± 0.003 | 0.790 ± 0.006 | 3.048 ± 0.027 | 1.753 ± 0.041 | - | - |
| large | `matmul_rect` | f64 | 4 | `1024x256 * 256x1024` | - | 1.566 ± 0.006 | 1.564 ± 0.009 | 4.412 ± 0.015 | 3.429 ± 0.152 | - | - |
| large | `matmul_rect` | f64 | 4 | `256x1024 * 1024x256` | - | 0.393 ± 0.002 | 0.393 ± 0.001 | 0.972 ± 0.007 | 0.971 ± 0.026 | - | - |
| large | `qr` | f64 | 4 | `1024x1024` | - | 18.623 ± 0.017 | 18.602 ± 0.051 | 45.389 ± 0.049 | 51.019 ± 0.118 | - | - |
| large | `qr` | f64 | 4 | `128x128` | - | 0.270 ± 0.001 | 0.269 ± 0.001 | 0.326 ± 0.002 | 0.537 ± 0.002 | - | - |
| large | `qr` | f64 | 4 | `256x256` | - | 0.780 ± 0.006 | 0.771 ± 0.001 | 1.416 ± 0.002 | 1.859 ± 0.019 | - | - |
| large | `qr` | f64 | 4 | `512x512` | - | 3.565 ± 0.011 | 3.537 ± 0.025 | 9.664 ± 0.025 | 11.072 ± 0.030 | - | - |
| large | `qr` | f64 | 4 | `64x64` | - | 0.061 ± 0.000 | 0.060 ± 0.000 | 0.094 ± 0.000 | 0.077 ± 0.002 | - | - |
| large | `solve` | f64 | 4 | `1024x1024,rhs=1` | - | 4.073 ± 0.014 | 3.781 ± 0.010 | 8.378 ± 0.006 | 7.744 ± 0.565 | - | - |
| large | `solve` | f64 | 4 | `1024x1024,rhs=16` | - | 4.349 ± 0.011 | 3.973 ± 0.005 | 9.314 ± 0.073 | 7.840 ± 0.761 | - | - |
| large | `solve` | f64 | 4 | `1024x1024,rhs=64` | - | 5.301 ± 0.007 | 4.671 ± 0.013 | 10.203 ± 0.059 | 8.645 ± 0.399 | - | - |
| large | `solve` | f64 | 4 | `128x128,rhs=1` | - | 0.068 ± 0.000 | 0.061 ± 0.000 | 0.116 ± 0.000 | 0.107 ± 0.002 | - | - |
| large | `solve` | f64 | 4 | `128x128,rhs=16` | - | 0.083 ± 0.001 | 0.070 ± 0.001 | 0.137 ± 0.001 | 0.374 ± 0.038 | - | - |
| large | `solve` | f64 | 4 | `128x128,rhs=64` | - | 0.131 ± 0.001 | 0.097 ± 0.001 | 0.170 ± 0.001 | 0.197 ± 0.010 | - | - |
| large | `solve` | f64 | 4 | `256x256,rhs=1` | - | 0.227 ± 0.002 | 0.188 ± 0.000 | 0.271 ± 0.002 | 0.584 ± 0.013 | - | - |
| large | `solve` | f64 | 4 | `256x256,rhs=16` | - | 0.264 ± 0.001 | 0.212 ± 0.005 | 0.335 ± 0.006 | 1.184 ± 0.063 | - | - |
| large | `solve` | f64 | 4 | `256x256,rhs=64` | - | 0.393 ± 0.003 | 0.292 ± 0.007 | 0.429 ± 0.005 | 0.532 ± 0.019 | - | - |
| large | `solve` | f64 | 4 | `512x512,rhs=1` | - | 0.891 ± 0.002 | 0.792 ± 0.002 | 1.653 ± 0.008 | 2.457 ± 0.287 | - | - |
| large | `solve` | f64 | 4 | `512x512,rhs=16` | - | 1.013 ± 0.012 | 0.873 ± 0.003 | 1.903 ± 0.010 | 2.715 ± 0.167 | - | - |
| large | `solve` | f64 | 4 | `512x512,rhs=64` | - | 1.418 ± 0.002 | 1.158 ± 0.004 | 2.216 ± 0.008 | 3.063 ± 0.383 | - | - |
| large | `solve` | f64 | 4 | `64x64,rhs=1` | - | 0.025 ± 0.000 | 0.023 ± 0.000 | 0.034 ± 0.000 | 0.032 ± 0.000 | - | - |
| large | `solve` | f64 | 4 | `64x64,rhs=16` | - | 0.032 ± 0.000 | 0.025 ± 0.000 | 0.044 ± 0.000 | 0.045 ± 0.002 | - | - |
| large | `solve` | f64 | 4 | `64x64,rhs=64` | - | 0.056 ± 0.000 | 0.036 ± 0.000 | 0.056 ± 0.001 | 0.108 ± 0.008 | - | - |
| large | `svd` | f64 | 4 | `1024x1024` | - | 136.426 ± 1.044 | 126.268 ± 0.251 | 233.395 ± 8.380 | 305.391 ± 2.996 | - | - |
| large | `svd` | f64 | 4 | `128x128` | - | 1.818 ± 0.001 | 1.817 ± 0.007 | 1.934 ± 0.004 | 2.186 ± 0.006 | - | - |
| large | `svd` | f64 | 4 | `256x256` | - | 8.768 ± 0.031 | 8.713 ± 0.017 | 9.465 ± 0.013 | 9.748 ± 0.075 | - | - |
| large | `svd` | f64 | 4 | `512x512` | - | 24.456 ± 0.033 | 24.446 ± 0.039 | 47.508 ± 0.051 | 71.208 ± 1.693 | - | - |
| large | `svd` | f64 | 4 | `64x64` | - | 0.458 ± 0.003 | 0.458 ± 0.001 | 0.471 ± 0.001 | 0.465 ± 0.005 | - | - |
| small | `eigh` | f64 | 4 | `16x16` | - | 0.021 ± 0.000 | 0.020 ± 0.000 | 0.022 ± 0.000 | 0.030 ± 0.000 | - | - |
| small | `eigh` | f64 | 4 | `2x2` | - | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `eigh` | f64 | 4 | `32x32` | - | 0.070 ± 0.000 | 0.070 ± 0.000 | 0.073 ± 0.000 | 0.083 ± 0.001 | - | - |
| small | `eigh` | f64 | 4 | `4x4` | - | 0.006 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `eigh` | f64 | 4 | `8x8` | - | 0.009 ± 0.000 | 0.008 ± 0.000 | 0.010 ± 0.000 | 0.013 ± 0.000 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 4 | `16x16` | - | 0.002 ± 0.000 | 0.006 ± 0.000 | 0.010 ± 0.000 | 0.096 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 4 | `2x2` | - | 0.002 ± 0.000 | 0.005 ± 0.000 | 0.009 ± 0.000 | 0.093 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 4 | `32x32` | - | 0.006 ± 0.000 | 0.009 ± 0.000 | 0.013 ± 0.000 | 0.098 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 4 | `4x4` | - | 0.002 ± 0.000 | 0.005 ± 0.000 | 0.009 ± 0.000 | 0.094 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 4 | `8x8` | - | 0.002 ± 0.000 | 0.006 ± 0.000 | 0.010 ± 0.000 | 0.095 ± 0.001 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `16x16` | - | 0.065 ± 0.000 | 0.046 ± 0.000 | 0.103 ± 0.001 | 0.028 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `2x2` | - | 0.029 ± 0.000 | 0.018 ± 0.000 | 0.080 ± 0.001 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `32x32` | - | 0.180 ± 0.005 | 0.131 ± 0.001 | 0.169 ± 0.003 | 0.088 ± 0.002 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `4x4` | - | 0.032 ± 0.000 | 0.020 ± 0.000 | 0.081 ± 0.002 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `8x8` | - | 0.040 ± 0.000 | 0.026 ± 0.000 | 0.086 ± 0.002 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `16x16` | - | 0.043 ± 0.000 | 0.045 ± 0.000 | 0.087 ± 0.001 | 0.029 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `2x2` | - | 0.024 ± 0.000 | 0.016 ± 0.000 | 0.068 ± 0.001 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `32x32` | - | 0.107 ± 0.002 | 0.129 ± 0.001 | 0.148 ± 0.001 | 0.088 ± 0.001 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `4x4` | - | 0.026 ± 0.000 | 0.019 ± 0.000 | 0.071 ± 0.000 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `8x8` | - | 0.030 ± 0.000 | 0.025 ± 0.000 | 0.073 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 4 | `16x16` | - | 0.081 ± 0.000 | 0.030 ± 0.000 | 0.146 ± 0.001 | 0.014 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 4 | `2x2` | - | 0.069 ± 0.000 | 0.023 ± 0.000 | 0.133 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 4 | `32x32` | - | 0.135 ± 0.001 | 0.057 ± 0.000 | 0.181 ± 0.004 | 0.024 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 4 | `4x4` | - | 0.071 ± 0.000 | 0.024 ± 0.000 | 0.132 ± 0.002 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 4 | `8x8` | - | 0.075 ± 0.000 | 0.025 ± 0.000 | 0.134 ± 0.002 | 0.015 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 4 | `16x16` | - | 0.070 ± 0.000 | 0.029 ± 0.000 | 0.116 ± 0.001 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 4 | `2x2` | - | 0.061 ± 0.000 | 0.022 ± 0.000 | 0.107 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 4 | `32x32` | - | 0.118 ± 0.001 | 0.056 ± 0.000 | 0.140 ± 0.001 | 0.023 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 4 | `4x4` | - | 0.062 ± 0.000 | 0.022 ± 0.000 | 0.108 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 4 | `8x8` | - | 0.065 ± 0.000 | 0.024 ± 0.000 | 0.109 ± 0.001 | 0.014 ± 0.000 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 4 | `16x16` | - | 0.019 ± 0.000 | 0.009 ± 0.000 | 0.031 ± 0.000 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 4 | `2x2` | - | 0.018 ± 0.000 | 0.008 ± 0.000 | 0.028 ± 0.000 | 0.008 ± 0.001 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 4 | `32x32` | - | 0.031 ± 0.001 | 0.021 ± 0.000 | 0.041 ± 0.000 | 0.013 ± 0.002 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 4 | `4x4` | - | 0.018 ± 0.000 | 0.008 ± 0.000 | 0.029 ± 0.000 | 0.009 ± 0.001 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 4 | `8x8` | - | 0.018 ± 0.000 | 0.009 ± 0.000 | 0.029 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 4 | `16x16` | - | 0.081 ± 0.000 | 0.041 ± 0.000 | 0.104 ± 0.002 | 0.013 ± 0.001 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 4 | `2x2` | - | 0.065 ± 0.000 | 0.029 ± 0.000 | 0.095 ± 0.002 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 4 | `32x32` | - | 0.154 ± 0.003 | 0.081 ± 0.001 | 0.131 ± 0.001 | 0.035 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 4 | `4x4` | - | 0.066 ± 0.000 | 0.030 ± 0.000 | 0.094 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 4 | `8x8` | - | 0.071 ± 0.000 | 0.033 ± 0.000 | 0.096 ± 0.001 | 0.014 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 4 | `16x16` | - | 0.070 ± 0.000 | 0.041 ± 0.000 | 0.108 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 4 | `2x2` | - | 0.060 ± 0.000 | 0.029 ± 0.000 | 0.097 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 4 | `32x32` | - | 0.130 ± 0.003 | 0.082 ± 0.001 | 0.134 ± 0.000 | 0.035 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 4 | `4x4` | - | 0.061 ± 0.000 | 0.031 ± 0.000 | 0.098 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 4 | `8x8` | - | 0.064 ± 0.000 | 0.033 ± 0.000 | 0.098 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 4 | `16x16,rhs=1` | - | 0.027 ± 0.000 | 0.028 ± 0.000 | 0.047 ± 0.000 | 0.014 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 4 | `2x2,rhs=1` | - | 0.024 ± 0.000 | 0.022 ± 0.000 | 0.043 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 4 | `32x32,rhs=1` | - | 0.031 ± 0.000 | 0.038 ± 0.000 | 0.053 ± 0.000 | 0.015 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 4 | `4x4,rhs=1` | - | 0.024 ± 0.001 | 0.023 ± 0.000 | 0.045 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 4 | `8x8,rhs=1` | - | 0.026 ± 0.000 | 0.024 ± 0.000 | 0.045 ± 0.000 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 4 | `16x16,rhs=1` | - | 0.033 ± 0.000 | 0.018 ± 0.000 | 0.219 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 4 | `2x2,rhs=1` | - | 0.029 ± 0.000 | 0.015 ± 0.000 | 0.213 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 4 | `32x32,rhs=1` | - | 0.040 ± 0.000 | 0.025 ± 0.000 | 0.231 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 4 | `4x4,rhs=1` | - | 0.029 ± 0.000 | 0.015 ± 0.000 | 0.213 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 4 | `8x8,rhs=1` | - | 0.030 ± 0.000 | 0.016 ± 0.000 | 0.213 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 4 | `16x16,rhs=1` | - | 0.027 ± 0.000 | 0.019 ± 0.000 | 0.095 ± 0.001 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 4 | `2x2,rhs=1` | - | 0.025 ± 0.000 | 0.015 ± 0.000 | 0.091 ± 0.000 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 4 | `32x32,rhs=1` | - | 0.032 ± 0.000 | 0.025 ± 0.000 | 0.109 ± 0.001 | 0.014 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 4 | `4x4,rhs=1` | - | 0.025 ± 0.000 | 0.015 ± 0.000 | 0.091 ± 0.000 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 4 | `8x8,rhs=1` | - | 0.026 ± 0.000 | 0.017 ± 0.000 | 0.091 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 4 | `16x16` | - | 0.054 ± 0.001 | 0.059 ± 0.000 | 0.072 ± 0.000 | 0.048 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 4 | `2x2` | - | 0.022 ± 0.000 | 0.013 ± 0.000 | 0.032 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 4 | `32x32` | - | 0.158 ± 0.001 | 0.203 ± 0.003 | 0.178 ± 0.001 | 0.136 ± 0.002 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 4 | `4x4` | - | 0.024 ± 0.000 | 0.017 ± 0.000 | 0.035 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 4 | `8x8` | - | 0.031 ± 0.000 | 0.026 ± 0.000 | 0.044 ± 0.000 | 0.015 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `16x16` | - | 0.090 ± 0.000 | 0.059 ± 0.000 | 0.171 ± 0.003 | 0.046 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `2x2` | - | 0.027 ± 0.000 | 0.013 ± 0.000 | 0.118 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `32x32` | - | 0.294 ± 0.002 | 0.204 ± 0.001 | 0.295 ± 0.003 | 0.135 ± 0.001 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `4x4` | - | 0.031 ± 0.000 | 0.017 ± 0.000 | 0.123 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `8x8` | - | 0.044 ± 0.000 | 0.027 ± 0.000 | 0.135 ± 0.001 | 0.014 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `16x16` | - | 0.053 ± 0.000 | 0.059 ± 0.000 | 0.118 ± 0.001 | 0.046 ± 0.001 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `2x2` | - | 0.022 ± 0.000 | 0.013 ± 0.000 | 0.075 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `32x32` | - | 0.162 ± 0.004 | 0.203 ± 0.003 | 0.226 ± 0.003 | 0.135 ± 0.001 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `4x4` | - | 0.024 ± 0.000 | 0.017 ± 0.000 | 0.080 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `8x8` | - | 0.030 ± 0.000 | 0.026 ± 0.000 | 0.089 ± 0.001 | 0.015 ± 0.000 | - | - |
| small | `matmul` | f64 | 4 | `16x16` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `matmul` | f64 | 4 | `2x2` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.005 ± 0.000 | - | - |
| small | `matmul` | f64 | 4 | `32x32` | - | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `matmul` | f64 | 4 | `4x4` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `matmul` | f64 | 4 | `64x64` | - | 0.007 ± 0.000 | 0.008 ± 0.000 | 0.017 ± 0.004 | 0.021 ± 0.002 | - | - |
| small | `matmul` | f64 | 4 | `8x8` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `qr` | f64 | 4 | `16x16` | - | 0.008 ± 0.000 | 0.008 ± 0.000 | 0.009 ± 0.000 | 0.013 ± 0.000 | - | - |
| small | `qr` | f64 | 4 | `2x2` | - | 0.004 ± 0.000 | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `qr` | f64 | 4 | `32x32` | - | 0.019 ± 0.000 | 0.018 ± 0.000 | 0.021 ± 0.000 | 0.022 ± 0.000 | - | - |
| small | `qr` | f64 | 4 | `4x4` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.008 ± 0.000 | - | - |
| small | `qr` | f64 | 4 | `8x8` | - | 0.006 ± 0.000 | 0.005 ± 0.000 | 0.006 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `16x16,rhs=1` | - | 0.007 ± 0.000 | 0.006 ± 0.000 | 0.013 ± 0.000 | 0.008 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `16x16,rhs=4` | - | 0.007 ± 0.000 | 0.006 ± 0.000 | 0.013 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `2x2,rhs=1` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.011 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `2x2,rhs=4` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.011 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `32x32,rhs=1` | - | 0.010 ± 0.000 | 0.008 ± 0.000 | 0.018 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `32x32,rhs=4` | - | 0.010 ± 0.000 | 0.008 ± 0.000 | 0.021 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `4x4,rhs=1` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.011 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `4x4,rhs=4` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.011 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `8x8,rhs=1` | - | 0.005 ± 0.000 | 0.005 ± 0.000 | 0.011 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `8x8,rhs=4` | - | 0.006 ± 0.000 | 0.005 ± 0.000 | 0.012 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `svd` | f64 | 4 | `16x16` | - | 0.035 ± 0.000 | 0.035 ± 0.000 | 0.044 ± 0.000 | 0.048 ± 0.000 | - | - |
| small | `svd` | f64 | 4 | `2x2` | - | 0.005 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.010 ± 0.000 | - | - |
| small | `svd` | f64 | 4 | `32x32` | - | 0.129 ± 0.001 | 0.128 ± 0.001 | 0.145 ± 0.000 | 0.134 ± 0.000 | - | - |
| small | `svd` | f64 | 4 | `4x4` | - | 0.007 ± 0.000 | 0.006 ± 0.000 | 0.010 ± 0.000 | 0.012 ± 0.000 | - | - |
| small | `svd` | f64 | 4 | `8x8` | - | 0.013 ± 0.000 | 0.012 ± 0.000 | 0.017 ± 0.000 | 0.019 ± 0.000 | - | - |

### Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`16x16xbatch1024 (native batch layout)`): `tenferro-eager` is 14.2x faster than the slowest successful cell (`jax-cpu`, 0.831 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`16x16xbatch1024 (native batch layout)`): `tenferro-trace` is 14.3x faster than the slowest successful cell (`jax-cpu`, 0.831 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`16x16xbatch16 (native batch layout)`): `tenferro-eager` is 15.1x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`16x16xbatch16 (native batch layout)`): `tenferro-trace` is 13.6x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`16x16xbatch64 (native batch layout)`): `tenferro-eager` is 11.4x faster than the slowest successful cell (`jax-cpu`, 0.101 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`16x16xbatch64 (native batch layout)`): `tenferro-trace` is 10.5x faster than the slowest successful cell (`jax-cpu`, 0.101 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch1024 (native batch layout)`): `tenferro-eager` is 27.4x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch1024 (native batch layout)`): `tenferro-trace` is 24.4x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch16 (native batch layout)`): `tenferro-eager` is 46.2x faster than the slowest successful cell (`jax-cpu`, 0.093 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch16 (native batch layout)`): `tenferro-trace` is 32.5x faster than the slowest successful cell (`jax-cpu`, 0.093 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch256 (native batch layout)`): `tenferro-eager` is 39.7x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch256 (native batch layout)`): `tenferro-trace` is 30.2x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch64 (native batch layout)`): `tenferro-eager` is 44.1x faster than the slowest successful cell (`jax-cpu`, 0.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch64 (native batch layout)`): `tenferro-trace` is 32.4x faster than the slowest successful cell (`jax-cpu`, 0.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch1024 (native batch layout)`): `tenferro-eager` is 17.0x faster than the slowest successful cell (`jax-cpu`, 0.181 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch1024 (native batch layout)`): `tenferro-trace` is 16.4x faster than the slowest successful cell (`jax-cpu`, 0.181 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch16 (native batch layout)`): `tenferro-eager` is 40.5x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch16 (native batch layout)`): `tenferro-trace` is 30.6x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch256 (native batch layout)`): `tenferro-eager` is 14.4x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch256 (native batch layout)`): `tenferro-trace` is 13.0x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch64 (native batch layout)`): `tenferro-eager` is 29.1x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch64 (native batch layout)`): `tenferro-trace` is 23.6x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`8x8xbatch16 (native batch layout)`): `tenferro-eager` is 25.4x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`8x8xbatch16 (native batch layout)`): `tenferro-trace` is 21.3x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`8x8xbatch64 (native batch layout)`): `tenferro-eager` is 13.0x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`8x8xbatch64 (native batch layout)`): `tenferro-trace` is 11.6x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=4, shape=`16x16xbatch1024 (native batch layout)`): `tenferro-eager` is 20.8x faster than the slowest successful cell (`pytorch-cpu`, 6.528 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=4, shape=`16x16xbatch1024 (native batch layout)`): `tenferro-trace` is 31.3x faster than the slowest successful cell (`pytorch-cpu`, 6.528 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=4, shape=`16x16xbatch256 (native batch layout)`): `tenferro-eager` is 15.8x faster than the slowest successful cell (`pytorch-cpu`, 1.663 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=4, shape=`16x16xbatch256 (native batch layout)`): `tenferro-trace` is 24.6x faster than the slowest successful cell (`pytorch-cpu`, 1.663 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=4, shape=`16x16xbatch64 (native batch layout)`): `tenferro-trace` is 13.8x faster than the slowest successful cell (`pytorch-cpu`, 0.459 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=4, shape=`4x4xbatch1024 (native batch layout)`): `tenferro-trace` is 13.5x faster than the slowest successful cell (`jax-cpu`, 0.529 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=4, shape=`8x8xbatch1024 (native batch layout)`): `tenferro-eager` is 30.7x faster than the slowest successful cell (`pytorch-cpu`, 4.584 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=4, shape=`8x8xbatch1024 (native batch layout)`): `tenferro-trace` is 39.4x faster than the slowest successful cell (`pytorch-cpu`, 4.584 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=4, shape=`8x8xbatch256 (native batch layout)`): `tenferro-eager` is 20.0x faster than the slowest successful cell (`pytorch-cpu`, 1.263 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=4, shape=`8x8xbatch256 (native batch layout)`): `tenferro-trace` is 27.8x faster than the slowest successful cell (`pytorch-cpu`, 1.263 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=4, shape=`8x8xbatch64 (native batch layout)`): `tenferro-trace` is 13.6x faster than the slowest successful cell (`pytorch-cpu`, 0.357 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`16x16`): `tenferro-eager` is 40.9x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`16x16`): `tenferro-trace` is 16.7x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`2x2`): `tenferro-eager` is 43.2x faster than the slowest successful cell (`jax-cpu`, 0.093 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`2x2`): `tenferro-trace` is 17.0x faster than the slowest successful cell (`jax-cpu`, 0.093 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`32x32`): `tenferro-eager` is 15.9x faster than the slowest successful cell (`jax-cpu`, 0.098 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`32x32`): `tenferro-trace` is 10.4x faster than the slowest successful cell (`jax-cpu`, 0.098 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`4x4`): `tenferro-eager` is 44.5x faster than the slowest successful cell (`jax-cpu`, 0.094 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`4x4`): `tenferro-trace` is 17.1x faster than the slowest successful cell (`jax-cpu`, 0.094 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`8x8`): `tenferro-eager` is 42.3x faster than the slowest successful cell (`jax-cpu`, 0.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`8x8`): `tenferro-trace` is 16.9x faster than the slowest successful cell (`jax-cpu`, 0.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_eigh_jvp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 10.1x faster than the slowest successful cell (`pytorch-cpu`, 0.080 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`16x16`): `jax-cpu` is 10.6x faster than the slowest successful cell (`pytorch-cpu`, 0.146 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 14.5x faster than the slowest successful cell (`pytorch-cpu`, 0.133 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 13.1x faster than the slowest successful cell (`pytorch-cpu`, 0.132 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 11.6x faster than the slowest successful cell (`pytorch-cpu`, 0.107 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 10.8x faster than the slowest successful cell (`pytorch-cpu`, 0.108 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 10.7x faster than the slowest successful cell (`pytorch-cpu`, 0.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 11.3x faster than the slowest successful cell (`pytorch-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`16x16,rhs=1`): `jax-cpu` is 18.5x faster than the slowest successful cell (`pytorch-cpu`, 0.219 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`16x16,rhs=1`): `tenferro-trace` is 12.0x faster than the slowest successful cell (`pytorch-cpu`, 0.219 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`2x2,rhs=1`): `jax-cpu` is 23.9x faster than the slowest successful cell (`pytorch-cpu`, 0.213 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`2x2,rhs=1`): `tenferro-trace` is 13.9x faster than the slowest successful cell (`pytorch-cpu`, 0.213 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`32x32,rhs=1`): `jax-cpu` is 18.5x faster than the slowest successful cell (`pytorch-cpu`, 0.231 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`4x4,rhs=1`): `jax-cpu` is 23.5x faster than the slowest successful cell (`pytorch-cpu`, 0.213 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`4x4,rhs=1`): `tenferro-trace` is 14.3x faster than the slowest successful cell (`pytorch-cpu`, 0.213 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`8x8,rhs=1`): `jax-cpu` is 22.0x faster than the slowest successful cell (`pytorch-cpu`, 0.213 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`8x8,rhs=1`): `tenferro-trace` is 13.1x faster than the slowest successful cell (`pytorch-cpu`, 0.213 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_jvp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 13.1x faster than the slowest successful cell (`pytorch-cpu`, 0.118 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_jvp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 10.5x faster than the slowest successful cell (`pytorch-cpu`, 0.123 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

### Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

No cell exceeded the conservative physical bound by more than 10x.

## Threads: 8

Source report: `data/results/evo2-zen5-16c/cpu/einsum/20261223_190908/cpu_ops_report.md`.


- Suite: `cpu/cpu_ops`
- Target profile: `evo2-zen5-16c`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/evo2-zen5-16c/cpu/einsum/20261223_190908/run.yaml`
- Timestamp: `2026-12-23T10:09:08.342856+00:00`

Latest run: `./scripts/run_all.sh 8`.

This file is generated from one CPU ops run under `data/results/evo2-zen5-16c/cpu/einsum/20261223_190908`.

- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

### CPU Information

- Model: `AMD RYZEN AI MAX+ 395 w/ Radeon 8060S`
- Vendor: `AuthenticAMD`
- Logical CPUs: `16`
- Sockets: `1`
- Cores per socket: `16`
- Threads per core: `1`
- NUMA nodes: `1`
- Transparent huge pages: `madvise (always [madvise] never)`
- Transparent huge page defrag: `madvise (always defer defer+madvise [madvise] never)`
- Python platform: `Linux-7.0.0-44-generic-x86_64-with-glibc2.39`
- L3 domains (shared CPUs): `0-7; 8-15`
- CPU boost: `disabled`
- Container: `none`

### Thread Environment

- OMP_NUM_THREADS: `8`
- OMP_THREAD_LIMIT: `8`
- OMP_DYNAMIC: `FALSE`
- RAYON_NUM_THREADS: `8`
- OPENBLAS_NUM_THREADS: `8`
- GOTO_NUM_THREADS: `8`
- MKL_NUM_THREADS: `8`
- VECLIB_MAXIMUM_THREADS: `8`
- VECLIB_NUM_THREADS: `8`
- NUMEXPR_NUM_THREADS: `8`
- BLIS_NUM_THREADS: `8`
- XLA_FLAGS: `--xla_cpu_multi_thread_eigen=true --xla_cpu_experimental_ynn_fusion_type= intra_op_parallelism_threads=8`

### Tenferro CPU BLAS Backend

- tenferro-rs features: `native`

### Python Backend Providers

- PyTorch: BLAS provider `mkl`, version `2.12.0+cpu`, BLAS_INFO `mkl`, LAPACK_INFO `mkl`
  - linked BLAS/LAPACK libs: `/home/shinaoka/work/tenferro-bench-weekly/checkout/.venv/lib/python3.12/site-packages/torch/lib/libgomp.so.1`
- JAX: dot backend `xla_cpu`, version `0.10.1`, jaxlib `0.10.1`, default backend `cpu`, LAPACK provider `none_detected`


- CSV: `data/results/evo2-zen5-16c/cpu/einsum/20261223_190908/cpu_ops_t8_20261223_190908.csv`

### CPU Benchmark Items

Small rows use time/memory-bounded batches, normalized per operation. Tenferro eager/trace share a CPU execution scope outside timing. Eager primal and backward rows reuse a borrowed session entered before sampling. A backward row times the forward pass plus `EagerTensor::backward` run through that session's engine, one operation per sample; its gradients are checked against scalar references before timing, and accumulated gradients are cleared after every sample, outside timing. Raw JSONL records contain batch durations and operation counts.

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| batched | `batched_eigh` | f64 | 8 | `16x16xbatch1024 (native batch layout)` | - | 2.384 ± 0.005 | 2.406 ± 0.005 | 18.065 ± 0.032 | 6.978 ± 2.199 | - | - |
| batched | `batched_eigh` | f64 | 8 | `16x16xbatch16 (native batch layout)` | - | 0.044 ± 0.000 | 0.043 ± 0.000 | 0.273 ± 0.001 | 0.245 ± 0.003 | - | - |
| batched | `batched_eigh` | f64 | 8 | `16x16xbatch256 (native batch layout)` | - | 0.596 ± 0.001 | 0.594 ± 0.001 | 4.562 ± 0.006 | 1.714 ± 0.495 | - | - |
| batched | `batched_eigh` | f64 | 8 | `16x16xbatch64 (native batch layout)` | - | 0.155 ± 0.000 | 0.154 ± 0.000 | 1.115 ± 0.002 | 0.390 ± 0.055 | - | - |
| batched | `batched_eigh` | f64 | 8 | `2x2xbatch1024 (native batch layout)` | - | 0.396 ± 0.001 | 0.393 ± 0.000 | 0.333 ± 0.001 | 0.285 ± 0.002 | - | - |
| batched | `batched_eigh` | f64 | 8 | `2x2xbatch16 (native batch layout)` | - | 0.011 ± 0.000 | 0.009 ± 0.000 | 0.011 ± 0.000 | 0.012 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 8 | `2x2xbatch256 (native batch layout)` | - | 0.102 ± 0.000 | 0.101 ± 0.000 | 0.088 ± 0.000 | 0.076 ± 0.001 | - | - |
| batched | `batched_eigh` | f64 | 8 | `2x2xbatch64 (native batch layout)` | - | 0.029 ± 0.000 | 0.028 ± 0.000 | 0.026 ± 0.000 | 0.022 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 8 | `4x4xbatch1024 (native batch layout)` | - | 0.235 ± 0.001 | 0.232 ± 0.000 | 1.731 ± 0.003 | 1.159 ± 0.012 | - | - |
| batched | `batched_eigh` | f64 | 8 | `4x4xbatch16 (native batch layout)` | - | 0.031 ± 0.000 | 0.030 ± 0.000 | 0.033 ± 0.000 | 0.035 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 8 | `4x4xbatch256 (native batch layout)` | - | 0.452 ± 0.000 | 0.450 ± 0.001 | 0.437 ± 0.000 | 0.449 ± 0.001 | - | - |
| batched | `batched_eigh` | f64 | 8 | `4x4xbatch64 (native batch layout)` | - | 0.116 ± 0.000 | 0.115 ± 0.000 | 0.113 ± 0.000 | 0.114 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 8 | `8x8xbatch1024 (native batch layout)` | - | 0.667 ± 0.003 | 0.666 ± 0.001 | 5.233 ± 0.004 | 2.253 ± 0.141 | - | - |
| batched | `batched_eigh` | f64 | 8 | `8x8xbatch16 (native batch layout)` | - | 0.084 ± 0.000 | 0.083 ± 0.000 | 0.087 ± 0.000 | 0.097 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 8 | `8x8xbatch256 (native batch layout)` | - | 0.173 ± 0.000 | 0.171 ± 0.000 | 1.317 ± 0.002 | 0.557 ± 0.012 | - | - |
| batched | `batched_eigh` | f64 | 8 | `8x8xbatch64 (native batch layout)` | - | 0.049 ± 0.000 | 0.048 ± 0.000 | 0.332 ± 0.000 | 0.375 ± 0.000 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `16x16xbatch1024 (native batch layout)` | - | 0.029 ± 0.000 | 0.032 ± 0.000 | 0.125 ± 0.004 | 0.816 ± 0.011 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `16x16xbatch16 (native batch layout)` | - | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.013 ± 0.000 | 0.097 ± 0.000 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `16x16xbatch256 (native batch layout)` | - | 0.012 ± 0.000 | 0.013 ± 0.000 | 0.035 ± 0.001 | 0.166 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `16x16xbatch64 (native batch layout)` | - | 0.008 ± 0.000 | 0.008 ± 0.000 | 0.018 ± 0.000 | 0.103 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `2x2xbatch1024 (native batch layout)` | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.029 ± 0.000 | 0.098 ± 0.000 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `2x2xbatch16 (native batch layout)` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.010 ± 0.000 | 0.095 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `2x2xbatch256 (native batch layout)` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.014 ± 0.000 | 0.098 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `2x2xbatch64 (native batch layout)` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.011 ± 0.000 | 0.097 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `4x4xbatch1024 (native batch layout)` | - | 0.009 ± 0.000 | 0.009 ± 0.000 | 0.043 ± 0.000 | 0.184 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `4x4xbatch16 (native batch layout)` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.011 ± 0.000 | 0.096 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `4x4xbatch256 (native batch layout)` | - | 0.007 ± 0.000 | 0.007 ± 0.000 | 0.034 ± 0.000 | 0.098 ± 0.000 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `4x4xbatch64 (native batch layout)` | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.016 ± 0.000 | 0.097 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `8x8xbatch1024 (native batch layout)` | - | 0.020 ± 0.000 | 0.020 ± 0.000 | 0.033 ± 0.000 | 0.292 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `8x8xbatch16 (native batch layout)` | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.012 ± 0.000 | 0.098 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `8x8xbatch256 (native batch layout)` | - | 0.010 ± 0.000 | 0.010 ± 0.000 | 0.018 ± 0.000 | 0.103 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `8x8xbatch64 (native batch layout)` | - | 0.007 ± 0.000 | 0.008 ± 0.000 | 0.013 ± 0.000 | 0.097 ± 0.001 | - | - |
| batched | `batched_qr` | f64 | 8 | `16x16xbatch1024 (native batch layout)` | - | 0.572 ± 0.004 | 0.571 ± 0.002 | 3.620 ± 0.037 | 1.651 ± 0.219 | - | - |
| batched | `batched_qr` | f64 | 8 | `16x16xbatch16 (native batch layout)` | - | 0.017 ± 0.000 | 0.016 ± 0.000 | 0.064 ± 0.000 | 0.090 ± 0.001 | - | - |
| batched | `batched_qr` | f64 | 8 | `16x16xbatch256 (native batch layout)` | - | 0.148 ± 0.000 | 0.147 ± 0.000 | 0.932 ± 0.004 | 0.352 ± 0.020 | - | - |
| batched | `batched_qr` | f64 | 8 | `16x16xbatch64 (native batch layout)` | - | 0.043 ± 0.000 | 0.042 ± 0.000 | 0.242 ± 0.001 | 0.243 ± 0.020 | - | - |
| batched | `batched_qr` | f64 | 8 | `2x2xbatch1024 (native batch layout)` | - | 0.228 ± 0.003 | 0.228 ± 0.000 | 0.135 ± 0.000 | 0.220 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 8 | `2x2xbatch16 (native batch layout)` | - | 0.008 ± 0.000 | 0.007 ± 0.000 | 0.007 ± 0.000 | 0.010 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 8 | `2x2xbatch256 (native batch layout)` | - | 0.060 ± 0.000 | 0.059 ± 0.000 | 0.038 ± 0.000 | 0.058 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 8 | `2x2xbatch64 (native batch layout)` | - | 0.018 ± 0.000 | 0.017 ± 0.000 | 0.013 ± 0.000 | 0.021 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 8 | `4x4xbatch1024 (native batch layout)` | - | 0.081 ± 0.000 | 0.077 ± 0.000 | 0.414 ± 0.001 | 0.643 ± 0.002 | - | - |
| batched | `batched_qr` | f64 | 8 | `4x4xbatch16 (native batch layout)` | - | 0.013 ± 0.000 | 0.012 ± 0.000 | 0.012 ± 0.000 | 0.017 ± 0.001 | - | - |
| batched | `batched_qr` | f64 | 8 | `4x4xbatch256 (native batch layout)` | - | 0.136 ± 0.000 | 0.136 ± 0.000 | 0.108 ± 0.000 | 0.164 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 8 | `4x4xbatch64 (native batch layout)` | - | 0.038 ± 0.000 | 0.037 ± 0.000 | 0.031 ± 0.000 | 0.044 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 8 | `8x8xbatch1024 (native batch layout)` | - | 0.202 ± 0.001 | 0.198 ± 0.000 | 1.075 ± 0.003 | 0.639 ± 0.020 | - | - |
| batched | `batched_qr` | f64 | 8 | `8x8xbatch16 (native batch layout)` | - | 0.028 ± 0.000 | 0.027 ± 0.000 | 0.022 ± 0.000 | 0.033 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 8 | `8x8xbatch256 (native batch layout)` | - | 0.056 ± 0.000 | 0.054 ± 0.000 | 0.279 ± 0.000 | 0.456 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 8 | `8x8xbatch64 (native batch layout)` | - | 0.101 ± 0.000 | 0.096 ± 0.001 | 0.074 ± 0.000 | 0.117 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 8 | `16x16xbatch1024 (native batch layout),rhs=1` | - | 0.218 ± 0.005 | 0.257 ± 0.002 | 0.475 ± 0.003 | 1.182 ± 0.044 | - | - |
| batched | `batched_solve` | f64 | 8 | `16x16xbatch16 (native batch layout),rhs=1` | - | 0.030 ± 0.000 | 0.027 ± 0.001 | 0.023 ± 0.000 | 0.040 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 8 | `16x16xbatch256 (native batch layout),rhs=1` | - | 0.062 ± 0.000 | 0.068 ± 0.001 | 0.141 ± 0.000 | 0.339 ± 0.014 | - | - |
| batched | `batched_solve` | f64 | 8 | `16x16xbatch64 (native batch layout),rhs=1` | - | 0.023 ± 0.000 | 0.022 ± 0.000 | 0.050 ± 0.000 | 0.131 ± 0.004 | - | - |
| batched | `batched_solve` | f64 | 8 | `2x2xbatch1024 (native batch layout),rhs=1` | - | 0.151 ± 0.000 | 0.113 ± 0.000 | 0.054 ± 0.000 | 0.230 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 8 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.007 ± 0.000 | 0.006 ± 0.000 | 0.013 ± 0.000 | 0.010 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 8 | `2x2xbatch256 (native batch layout),rhs=1` | - | 0.042 ± 0.000 | 0.032 ± 0.000 | 0.025 ± 0.000 | 0.062 ± 0.001 | - | - |
| batched | `batched_solve` | f64 | 8 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.014 ± 0.000 | 0.011 ± 0.000 | 0.017 ± 0.000 | 0.019 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 8 | `4x4xbatch1024 (native batch layout),rhs=1` | - | 0.038 ± 0.000 | 0.046 ± 0.000 | 0.075 ± 0.000 | 0.327 ± 0.001 | - | - |
| batched | `batched_solve` | f64 | 8 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.009 ± 0.000 | 0.007 ± 0.000 | 0.015 ± 0.000 | 0.013 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 8 | `4x4xbatch256 (native batch layout),rhs=1` | - | 0.059 ± 0.001 | 0.050 ± 0.000 | 0.029 ± 0.000 | 0.086 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 8 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.019 ± 0.000 | 0.016 ± 0.000 | 0.018 ± 0.000 | 0.026 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 8 | `8x8xbatch1024 (native batch layout),rhs=1` | - | 0.084 ± 0.000 | 0.091 ± 0.000 | 0.204 ± 0.001 | 0.649 ± 0.010 | - | - |
| batched | `batched_solve` | f64 | 8 | `8x8xbatch16 (native batch layout),rhs=1` | - | 0.014 ± 0.000 | 0.012 ± 0.000 | 0.018 ± 0.000 | 0.014 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 8 | `8x8xbatch256 (native batch layout),rhs=1` | - | 0.028 ± 0.001 | 0.028 ± 0.000 | 0.067 ± 0.000 | 0.171 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 8 | `8x8xbatch64 (native batch layout),rhs=1` | - | 0.040 ± 0.000 | 0.037 ± 0.000 | 0.027 ± 0.000 | 0.048 ± 0.001 | - | - |
| batched | `batched_svd` | f64 | 8 | `16x16xbatch1024 (native batch layout)` | - | 4.137 ± 0.006 | 4.131 ± 0.008 | 39.860 ± 0.068 | 6.602 ± 4.832 | - | - |
| batched | `batched_svd` | f64 | 8 | `16x16xbatch16 (native batch layout)` | - | 0.072 ± 0.000 | 0.071 ± 0.000 | 0.614 ± 0.001 | 0.238 ± 0.004 | - | - |
| batched | `batched_svd` | f64 | 8 | `16x16xbatch256 (native batch layout)` | - | 1.038 ± 0.001 | 1.031 ± 0.001 | 10.019 ± 0.029 | 2.643 ± 0.348 | - | - |
| batched | `batched_svd` | f64 | 8 | `16x16xbatch64 (native batch layout)` | - | 0.265 ± 0.000 | 0.264 ± 0.001 | 2.490 ± 0.004 | 0.676 ± 0.219 | - | - |
| batched | `batched_svd` | f64 | 8 | `2x2xbatch1024 (native batch layout)` | - | 0.890 ± 0.002 | 0.888 ± 0.002 | 0.894 ± 0.001 | 1.042 ± 0.014 | - | - |
| batched | `batched_svd` | f64 | 8 | `2x2xbatch16 (native batch layout)` | - | 0.019 ± 0.000 | 0.017 ± 0.000 | 0.020 ± 0.000 | 0.025 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 8 | `2x2xbatch256 (native batch layout)` | - | 0.226 ± 0.001 | 0.226 ± 0.000 | 0.228 ± 0.001 | 0.262 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 8 | `2x2xbatch64 (native batch layout)` | - | 0.060 ± 0.000 | 0.060 ± 0.000 | 0.062 ± 0.000 | 0.073 ± 0.001 | - | - |
| batched | `batched_svd` | f64 | 8 | `4x4xbatch1024 (native batch layout)` | - | 0.379 ± 0.001 | 0.375 ± 0.000 | 3.587 ± 0.004 | 1.106 ± 0.005 | - | - |
| batched | `batched_svd` | f64 | 8 | `4x4xbatch16 (native batch layout)` | - | 0.049 ± 0.000 | 0.048 ± 0.000 | 0.062 ± 0.000 | 0.061 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 8 | `4x4xbatch256 (native batch layout)` | - | 0.731 ± 0.000 | 0.730 ± 0.001 | 0.903 ± 0.001 | 0.844 ± 0.001 | - | - |
| batched | `batched_svd` | f64 | 8 | `4x4xbatch64 (native batch layout)` | - | 0.186 ± 0.000 | 0.185 ± 0.000 | 0.230 ± 0.001 | 0.214 ± 0.001 | - | - |
| batched | `batched_svd` | f64 | 8 | `8x8xbatch1024 (native batch layout)` | - | 1.143 ± 0.002 | 1.139 ± 0.001 | 12.239 ± 0.018 | 2.807 ± 0.376 | - | - |
| batched | `batched_svd` | f64 | 8 | `8x8xbatch16 (native batch layout)` | - | 0.144 ± 0.000 | 0.142 ± 0.000 | 0.196 ± 0.001 | 0.172 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 8 | `8x8xbatch256 (native batch layout)` | - | 0.292 ± 0.000 | 0.290 ± 0.000 | 3.068 ± 0.005 | 0.613 ± 0.073 | - | - |
| batched | `batched_svd` | f64 | 8 | `8x8xbatch64 (native batch layout)` | - | 0.080 ± 0.000 | 0.079 ± 0.000 | 0.769 ± 0.001 | 0.461 ± 0.015 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `16x16xbatch1024 (native batch layout)` | - | 0.216 ± 0.003 | 0.117 ± 0.000 | 6.317 ± 0.044 | 1.916 ± 0.060 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `16x16xbatch16 (native batch layout)` | - | 0.034 ± 0.000 | 0.023 ± 0.000 | 0.169 ± 0.001 | 0.035 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `16x16xbatch256 (native batch layout)` | - | 0.085 ± 0.001 | 0.051 ± 0.000 | 1.613 ± 0.006 | 0.488 ± 0.008 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `16x16xbatch64 (native batch layout)` | - | 0.047 ± 0.001 | 0.029 ± 0.000 | 0.450 ± 0.001 | 0.123 ± 0.002 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `2x2xbatch1024 (native batch layout)` | - | 0.025 ± 0.000 | 0.015 ± 0.000 | 0.126 ± 0.001 | 0.016 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `2x2xbatch16 (native batch layout)` | - | 0.018 ± 0.000 | 0.008 ± 0.000 | 0.069 ± 0.001 | 0.008 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `2x2xbatch256 (native batch layout)` | - | 0.020 ± 0.000 | 0.010 ± 0.000 | 0.083 ± 0.000 | 0.014 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `2x2xbatch64 (native batch layout)` | - | 0.019 ± 0.000 | 0.009 ± 0.000 | 0.071 ± 0.000 | 0.010 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `4x4xbatch1024 (native batch layout)` | - | 0.051 ± 0.000 | 0.032 ± 0.000 | 0.174 ± 0.002 | 0.549 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `4x4xbatch16 (native batch layout)` | - | 0.020 ± 0.001 | 0.010 ± 0.000 | 0.072 ± 0.000 | 0.013 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `4x4xbatch256 (native batch layout)` | - | 0.036 ± 0.000 | 0.025 ± 0.000 | 0.143 ± 0.000 | 0.141 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `4x4xbatch64 (native batch layout)` | - | 0.023 ± 0.000 | 0.013 ± 0.000 | 0.087 ± 0.000 | 0.038 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `8x8xbatch1024 (native batch layout)` | - | 0.109 ± 0.000 | 0.077 ± 0.000 | 4.613 ± 0.019 | 0.847 ± 0.049 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `8x8xbatch16 (native batch layout)` | - | 0.025 ± 0.000 | 0.015 ± 0.000 | 0.143 ± 0.000 | 0.016 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `8x8xbatch256 (native batch layout)` | - | 0.053 ± 0.001 | 0.035 ± 0.000 | 1.220 ± 0.010 | 0.213 ± 0.002 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `8x8xbatch64 (native batch layout)` | - | 0.037 ± 0.000 | 0.026 ± 0.000 | 0.359 ± 0.001 | 0.057 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `16x16xbatch1024 (native batch layout),rhs=1` | - | 0.450 ± 0.002 | 1.066 ± 0.004 | 0.940 ± 0.006 | 2.567 ± 0.901 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `16x16xbatch16 (native batch layout),rhs=1` | - | 0.060 ± 0.000 | 0.111 ± 0.001 | 0.081 ± 0.000 | 0.063 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `16x16xbatch256 (native batch layout),rhs=1` | - | 0.138 ± 0.002 | 0.298 ± 0.004 | 0.347 ± 0.001 | 0.664 ± 0.019 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `16x16xbatch64 (native batch layout),rhs=1` | - | 0.087 ± 0.001 | 0.151 ± 0.006 | 0.166 ± 0.001 | 0.217 ± 0.003 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `2x2xbatch1024 (native batch layout),rhs=1` | - | 0.270 ± 0.001 | 0.529 ± 0.000 | 0.134 ± 0.000 | 0.470 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.029 ± 0.000 | 0.031 ± 0.000 | 0.051 ± 0.000 | 0.018 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `2x2xbatch256 (native batch layout),rhs=1` | - | 0.087 ± 0.000 | 0.149 ± 0.000 | 0.072 ± 0.000 | 0.124 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.041 ± 0.001 | 0.055 ± 0.000 | 0.056 ± 0.000 | 0.037 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `4x4xbatch1024 (native batch layout),rhs=1` | - | 0.216 ± 0.001 | 0.361 ± 0.001 | 0.213 ± 0.001 | 0.661 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.031 ± 0.000 | 0.035 ± 0.000 | 0.053 ± 0.000 | 0.017 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `4x4xbatch256 (native batch layout),rhs=1` | - | 0.108 ± 0.000 | 0.211 ± 0.001 | 0.092 ± 0.000 | 0.173 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.047 ± 0.001 | 0.070 ± 0.000 | 0.061 ± 0.000 | 0.050 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `8x8xbatch1024 (native batch layout),rhs=1` | - | 0.192 ± 0.001 | 0.413 ± 0.003 | 0.535 ± 0.003 | 1.193 ± 0.044 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `8x8xbatch16 (native batch layout),rhs=1` | - | 0.039 ± 0.000 | 0.055 ± 0.000 | 0.062 ± 0.000 | 0.027 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `8x8xbatch256 (native batch layout),rhs=1` | - | 0.125 ± 0.002 | 0.224 ± 0.000 | 0.220 ± 0.001 | 0.312 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `8x8xbatch64 (native batch layout),rhs=1` | - | 0.077 ± 0.000 | 0.152 ± 0.000 | 0.092 ± 0.000 | 0.087 ± 0.001 | - | - |
| large | `eigh` | f64 | 8 | `1024x1024` | - | 21.560 ± 0.035 | 21.629 ± 0.062 | 89.673 ± 25.523 | 133.584 ± 23.347 | - | - |
| large | `eigh` | f64 | 8 | `128x128` | - | 1.173 ± 0.002 | 1.191 ± 0.026 | 0.979 ± 0.007 | 1.223 ± 0.004 | - | - |
| large | `eigh` | f64 | 8 | `256x256` | - | 3.844 ± 0.011 | 3.864 ± 0.139 | 3.733 ± 0.024 | 5.254 ± 0.137 | - | - |
| large | `eigh` | f64 | 8 | `512x512` | - | 4.543 ± 0.010 | 4.362 ± 0.017 | 13.340 ± 0.414 | 24.494 ± 0.674 | - | - |
| large | `eigh` | f64 | 8 | `64x64` | - | 0.256 ± 0.001 | 0.255 ± 0.000 | 0.189 ± 0.001 | 0.293 ± 0.000 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 8 | `1024x1024` | - | 56.987 ± 0.345 | 56.383 ± 0.932 | 91.802 ± 0.431 | 104.957 ± 6.831 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 8 | `256x256` | - | 7.816 ± 0.079 | 6.190 ± 0.014 | 4.076 ± 1.000 | 5.728 ± 0.135 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 8 | `512x512` | - | 10.220 ± 0.015 | 12.089 ± 0.027 | 14.618 ± 0.094 | 25.734 ± 1.254 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 8 | `1024x1024` | - | 31.904 ± 0.134 | 54.999 ± 0.931 | 65.428 ± 0.641 | 107.191 ± 4.697 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 8 | `256x256` | - | 4.065 ± 0.025 | 6.193 ± 0.021 | 2.886 ± 0.011 | 5.630 ± 0.258 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 8 | `512x512` | - | 5.677 ± 0.045 | 12.023 ± 0.021 | 11.722 ± 0.041 | 25.750 ± 1.128 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 8 | `1024x1024` | - | 50.006 ± 0.213 | 28.831 ± 0.082 | 106.676 ± 0.830 | 43.303 ± 2.368 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 8 | `256x256` | - | 1.831 ± 0.016 | 1.312 ± 0.003 | 2.490 ± 0.022 | 1.324 ± 0.165 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 8 | `512x512` | - | 8.422 ± 0.086 | 5.403 ± 0.024 | 17.508 ± 0.136 | 6.988 ± 0.238 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 8 | `1024x1024` | - | 50.186 ± 1.596 | 32.249 ± 0.143 | 49.407 ± 0.196 | 41.691 ± 1.397 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 8 | `256x256` | - | 1.519 ± 0.004 | 1.374 ± 0.010 | 1.271 ± 0.008 | 1.307 ± 0.020 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 8 | `512x512` | - | 7.244 ± 0.029 | 6.129 ± 0.027 | 7.801 ± 0.221 | 7.463 ± 0.431 | - | - |
| large | `grad_sum_matmul` | f64 | 8 | `1024x1024` | - | 3.201 ± 0.010 | 3.190 ± 0.006 | 9.977 ± 0.024 | 7.776 ± 0.738 | - | - |
| large | `grad_sum_matmul` | f64 | 8 | `128x128` | - | 0.017 ± 0.000 | 0.017 ± 0.000 | 0.034 ± 0.000 | 0.061 ± 0.002 | - | - |
| large | `grad_sum_matmul` | f64 | 8 | `256x256` | - | 0.067 ± 0.000 | 0.067 ± 0.001 | 0.154 ± 0.001 | 0.252 ± 0.028 | - | - |
| large | `grad_sum_matmul` | f64 | 8 | `512x512` | - | 0.442 ± 0.008 | 0.439 ± 0.007 | 1.676 ± 0.007 | 1.683 ± 0.142 | - | - |
| large | `grad_sum_matmul` | f64 | 8 | `64x64` | - | 0.009 ± 0.000 | 0.009 ± 0.000 | 0.013 ± 0.009 | 0.023 ± 0.004 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 8 | `1024x1024` | - | 12.382 ± 0.039 | 11.104 ± 0.152 | 27.517 ± 0.075 | 21.255 ± 0.994 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 8 | `128x128` | - | 0.071 ± 0.001 | 0.047 ± 0.000 | 0.121 ± 0.001 | 0.137 ± 0.001 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 8 | `256x256` | - | 0.245 ± 0.002 | 0.197 ± 0.001 | 0.485 ± 0.002 | 0.624 ± 0.182 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 8 | `512x512` | - | 1.612 ± 0.027 | 1.657 ± 0.063 | 4.345 ± 0.018 | 3.277 ± 0.180 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 8 | `64x64` | - | 0.037 ± 0.001 | 0.024 ± 0.000 | 0.055 ± 0.000 | 0.052 ± 0.001 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 8 | `1024x1024` | - | 76.499 ± 0.233 | 45.566 ± 0.058 | 78.267 ± 0.371 | 87.304 ± 4.276 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 8 | `256x256` | - | 2.551 ± 0.019 | 2.013 ± 0.005 | 2.809 ± 0.572 | 3.110 ± 0.130 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 8 | `512x512` | - | 12.798 ± 0.508 | 9.100 ± 0.032 | 13.133 ± 0.335 | 16.939 ± 1.940 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 8 | `1024x1024` | - | 62.493 ± 0.287 | 46.511 ± 0.245 | 76.146 ± 0.428 | 86.671 ± 7.238 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 8 | `256x256` | - | 1.808 ± 0.007 | 2.010 ± 0.007 | 2.317 ± 0.016 | 3.372 ± 0.103 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 8 | `512x512` | - | 9.938 ± 0.032 | 8.997 ± 0.018 | 14.851 ± 0.286 | 17.739 ± 1.943 | - | - |
| large | `grad_sum_solve_backward` | f64 | 8 | `1024x1024,rhs=1` | - | 2.934 ± 0.163 | 8.723 ± 0.159 | 6.620 ± 0.076 | 8.130 ± 0.406 | - | - |
| large | `grad_sum_solve_backward` | f64 | 8 | `128x128,rhs=1` | - | 0.097 ± 0.002 | 0.205 ± 0.001 | 0.171 ± 0.000 | 0.127 ± 0.001 | - | - |
| large | `grad_sum_solve_backward` | f64 | 8 | `256x256,rhs=1` | - | 0.252 ± 0.003 | 0.616 ± 0.001 | 0.519 ± 0.010 | 0.776 ± 0.617 | - | - |
| large | `grad_sum_solve_backward` | f64 | 8 | `512x512,rhs=1` | - | 0.759 ± 0.066 | 2.070 ± 0.003 | 1.801 ± 0.021 | 2.440 ± 0.133 | - | - |
| large | `grad_sum_solve_backward` | f64 | 8 | `64x64,rhs=1` | - | 0.051 ± 0.001 | 0.086 ± 0.000 | 0.074 ± 0.000 | 0.042 ± 0.001 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 8 | `1024x1024,rhs=1` | - | 6.233 ± 0.021 | 5.721 ± 0.013 | 5.473 ± 0.046 | 7.309 ± 0.995 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 8 | `256x256,rhs=1` | - | 0.439 ± 0.005 | 0.393 ± 0.001 | 1.320 ± 0.713 | 0.583 ± 0.024 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 8 | `512x512,rhs=1` | - | 1.468 ± 0.060 | 1.365 ± 0.006 | 1.327 ± 0.027 | 1.949 ± 0.145 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 8 | `1024x1024,rhs=1` | - | 2.805 ± 0.029 | 5.488 ± 0.010 | 9.022 ± 0.042 | 6.995 ± 1.618 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 8 | `256x256,rhs=1` | - | 0.239 ± 0.001 | 0.400 ± 0.001 | 0.584 ± 0.016 | 0.552 ± 0.070 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 8 | `512x512,rhs=1` | - | 0.761 ± 0.004 | 1.348 ± 0.027 | 1.951 ± 0.011 | 2.184 ± 0.097 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 8 | `1024x1024` | - | 112.339 ± 0.521 | 174.176 ± 0.717 | 219.760 ± 4.004 | 314.391 ± 5.666 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 8 | `128x128` | - | 1.848 ± 0.002 | 2.705 ± 0.011 | 2.037 ± 0.005 | 2.554 ± 0.271 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 8 | `256x256` | - | 8.994 ± 0.036 | 13.680 ± 0.107 | 9.281 ± 0.025 | 10.986 ± 0.482 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 8 | `512x512` | - | 22.441 ± 0.025 | 36.086 ± 0.071 | 50.136 ± 0.272 | 76.419 ± 1.411 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 8 | `64x64` | - | 0.498 ± 0.002 | 0.696 ± 0.002 | 0.529 ± 0.003 | 0.512 ± 0.010 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 8 | `1024x1024` | - | 226.608 ± 0.959 | 160.726 ± 0.762 | 238.952 ± 1.177 | 319.813 ± 3.739 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 8 | `256x256` | - | 17.733 ± 0.113 | 13.640 ± 0.082 | 12.265 ± 0.075 | 10.823 ± 0.941 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 8 | `512x512` | - | 44.355 ± 0.193 | 36.326 ± 0.180 | 48.745 ± 0.095 | 76.464 ± 3.302 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 8 | `1024x1024` | - | 111.967 ± 0.211 | 173.720 ± 1.332 | 208.725 ± 3.791 | 325.901 ± 21.654 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 8 | `256x256` | - | 9.104 ± 0.027 | 13.722 ± 0.025 | 11.368 ± 0.065 | 11.213 ± 1.094 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 8 | `512x512` | - | 22.287 ± 0.100 | 35.953 ± 0.014 | 48.304 ± 0.465 | 76.400 ± 1.071 | - | - |
| large | `matmul` | f64 | 8 | `1024x1024` | - | 3.172 ± 0.008 | 3.161 ± 0.006 | 9.166 ± 0.031 | 7.203 ± 0.210 | - | - |
| large | `matmul` | f64 | 8 | `128x128` | - | 0.014 ± 0.000 | 0.014 ± 0.000 | 0.038 ± 0.000 | 0.073 ± 0.005 | - | - |
| large | `matmul` | f64 | 8 | `256x256` | - | 0.059 ± 0.001 | 0.059 ± 0.001 | 0.164 ± 0.003 | 0.226 ± 0.013 | - | - |
| large | `matmul` | f64 | 8 | `512x512` | - | 0.420 ± 0.008 | 0.423 ± 0.005 | 1.592 ± 0.011 | 1.204 ± 0.318 | - | - |
| large | `matmul_rect` | f64 | 8 | `1024x256 * 256x1024` | - | 0.816 ± 0.006 | 0.808 ± 0.005 | 2.369 ± 0.034 | 2.008 ± 0.088 | - | - |
| large | `matmul_rect` | f64 | 8 | `256x1024 * 1024x256` | - | 0.214 ± 0.001 | 0.215 ± 0.001 | 0.538 ± 0.007 | 0.655 ± 0.030 | - | - |
| large | `qr` | f64 | 8 | `1024x1024` | - | 11.813 ± 0.063 | 11.651 ± 0.022 | 32.867 ± 0.101 | 53.328 ± 9.463 | - | - |
| large | `qr` | f64 | 8 | `128x128` | - | 0.270 ± 0.001 | 0.269 ± 0.001 | 0.294 ± 0.001 | 0.567 ± 0.003 | - | - |
| large | `qr` | f64 | 8 | `256x256` | - | 0.714 ± 0.006 | 0.701 ± 0.003 | 1.231 ± 0.002 | 2.272 ± 0.193 | - | - |
| large | `qr` | f64 | 8 | `512x512` | - | 2.622 ± 0.017 | 2.569 ± 0.019 | 7.110 ± 0.023 | 12.914 ± 0.085 | - | - |
| large | `qr` | f64 | 8 | `64x64` | - | 0.061 ± 0.000 | 0.060 ± 0.000 | 0.110 ± 0.000 | 0.077 ± 0.002 | - | - |
| large | `solve` | f64 | 8 | `1024x1024,rhs=1` | - | 2.870 ± 0.010 | 2.557 ± 0.006 | 5.750 ± 0.045 | 7.628 ± 7.344 | - | - |
| large | `solve` | f64 | 8 | `1024x1024,rhs=16` | - | 3.096 ± 0.010 | 2.721 ± 0.007 | 6.104 ± 0.047 | 8.887 ± 0.624 | - | - |
| large | `solve` | f64 | 8 | `1024x1024,rhs=64` | - | 3.949 ± 0.009 | 3.375 ± 0.010 | 7.489 ± 0.144 | 15.597 ± 61.802 | - | - |
| large | `solve` | f64 | 8 | `128x128,rhs=1` | - | 0.068 ± 0.000 | 0.061 ± 0.000 | 0.117 ± 0.000 | 0.106 ± 0.000 | - | - |
| large | `solve` | f64 | 8 | `128x128,rhs=16` | - | 0.083 ± 0.001 | 0.070 ± 0.001 | 0.144 ± 0.001 | 0.185 ± 0.004 | - | - |
| large | `solve` | f64 | 8 | `128x128,rhs=64` | - | 0.136 ± 0.001 | 0.098 ± 0.001 | 0.167 ± 0.002 | 0.208 ± 0.005 | - | - |
| large | `solve` | f64 | 8 | `256x256,rhs=1` | - | 0.203 ± 0.001 | 0.187 ± 0.001 | 0.411 ± 0.003 | 0.650 ± 0.155 | - | - |
| large | `solve` | f64 | 8 | `256x256,rhs=16` | - | 0.238 ± 0.003 | 0.209 ± 0.002 | 0.476 ± 0.011 | 0.725 ± 0.034 | - | - |
| large | `solve` | f64 | 8 | `256x256,rhs=64` | - | 0.362 ± 0.002 | 0.280 ± 0.006 | 0.556 ± 0.012 | 0.808 ± 0.040 | - | - |
| large | `solve` | f64 | 8 | `512x512,rhs=1` | - | 0.759 ± 0.005 | 0.610 ± 0.002 | 1.524 ± 0.028 | 2.313 ± 0.338 | - | - |
| large | `solve` | f64 | 8 | `512x512,rhs=16` | - | 0.878 ± 0.005 | 0.682 ± 0.004 | 1.623 ± 0.018 | 2.537 ± 0.230 | - | - |
| large | `solve` | f64 | 8 | `512x512,rhs=64` | - | 1.246 ± 0.005 | 0.985 ± 0.006 | 2.037 ± 0.267 | 2.698 ± 0.220 | - | - |
| large | `solve` | f64 | 8 | `64x64,rhs=1` | - | 0.025 ± 0.000 | 0.023 ± 0.000 | 0.035 ± 0.000 | 0.032 ± 0.001 | - | - |
| large | `solve` | f64 | 8 | `64x64,rhs=16` | - | 0.032 ± 0.000 | 0.025 ± 0.000 | 0.045 ± 0.000 | 0.063 ± 0.001 | - | - |
| large | `solve` | f64 | 8 | `64x64,rhs=64` | - | 0.056 ± 0.000 | 0.036 ± 0.000 | 0.052 ± 0.001 | 0.630 ± 0.882 | - | - |
| large | `svd` | f64 | 8 | `1024x1024` | - | 105.672 ± 0.455 | 96.836 ± 0.138 | 185.528 ± 1.033 | 294.624 ± 7.401 | - | - |
| large | `svd` | f64 | 8 | `128x128` | - | 1.821 ± 0.005 | 1.825 ± 0.001 | 1.890 ± 0.005 | 2.120 ± 0.028 | - | - |
| large | `svd` | f64 | 8 | `256x256` | - | 8.849 ± 0.012 | 8.784 ± 0.019 | 8.831 ± 0.011 | 10.020 ± 1.143 | - | - |
| large | `svd` | f64 | 8 | `512x512` | - | 21.320 ± 0.062 | 21.258 ± 0.036 | 40.832 ± 0.059 | 72.875 ± 2.785 | - | - |
| large | `svd` | f64 | 8 | `64x64` | - | 0.457 ± 0.001 | 0.457 ± 0.001 | 0.471 ± 0.001 | 0.472 ± 0.001 | - | - |
| small | `eigh` | f64 | 8 | `16x16` | - | 0.021 ± 0.000 | 0.021 ± 0.000 | 0.022 ± 0.000 | 0.030 ± 0.000 | - | - |
| small | `eigh` | f64 | 8 | `2x2` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `eigh` | f64 | 8 | `32x32` | - | 0.071 ± 0.000 | 0.070 ± 0.000 | 0.076 ± 0.000 | 0.083 ± 0.000 | - | - |
| small | `eigh` | f64 | 8 | `4x4` | - | 0.006 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `eigh` | f64 | 8 | `8x8` | - | 0.009 ± 0.000 | 0.009 ± 0.000 | 0.010 ± 0.000 | 0.013 ± 0.000 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 8 | `16x16` | - | 0.002 ± 0.000 | 0.006 ± 0.000 | 0.010 ± 0.000 | 0.098 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 8 | `2x2` | - | 0.002 ± 0.000 | 0.005 ± 0.000 | 0.009 ± 0.000 | 0.093 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 8 | `32x32` | - | 0.006 ± 0.000 | 0.009 ± 0.000 | 0.016 ± 0.000 | 0.097 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 8 | `4x4` | - | 0.002 ± 0.000 | 0.005 ± 0.000 | 0.009 ± 0.000 | 0.094 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 8 | `8x8` | - | 0.002 ± 0.000 | 0.006 ± 0.000 | 0.010 ± 0.000 | 0.097 ± 0.001 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 8 | `16x16` | - | 0.065 ± 0.000 | 0.047 ± 0.000 | 0.104 ± 0.001 | 0.028 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 8 | `2x2` | - | 0.029 ± 0.000 | 0.018 ± 0.000 | 0.080 ± 0.001 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 8 | `32x32` | - | 0.179 ± 0.004 | 0.131 ± 0.002 | 0.174 ± 0.003 | 0.088 ± 0.002 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 8 | `4x4` | - | 0.032 ± 0.000 | 0.020 ± 0.000 | 0.082 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 8 | `8x8` | - | 0.039 ± 0.000 | 0.027 ± 0.000 | 0.086 ± 0.002 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 8 | `16x16` | - | 0.043 ± 0.000 | 0.045 ± 0.000 | 0.088 ± 0.000 | 0.029 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 8 | `2x2` | - | 0.025 ± 0.000 | 0.017 ± 0.000 | 0.068 ± 0.001 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 8 | `32x32` | - | 0.105 ± 0.001 | 0.128 ± 0.001 | 0.152 ± 0.001 | 0.088 ± 0.001 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 8 | `4x4` | - | 0.026 ± 0.000 | 0.019 ± 0.000 | 0.070 ± 0.000 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 8 | `8x8` | - | 0.030 ± 0.000 | 0.025 ± 0.000 | 0.073 ± 0.001 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 8 | `16x16` | - | 0.081 ± 0.001 | 0.030 ± 0.000 | 0.148 ± 0.001 | 0.014 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 8 | `2x2` | - | 0.072 ± 0.000 | 0.024 ± 0.000 | 0.136 ± 0.002 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 8 | `32x32` | - | 0.133 ± 0.001 | 0.057 ± 0.000 | 0.231 ± 0.004 | 0.034 ± 0.004 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 8 | `4x4` | - | 0.072 ± 0.000 | 0.024 ± 0.000 | 0.135 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 8 | `8x8` | - | 0.076 ± 0.000 | 0.026 ± 0.000 | 0.136 ± 0.002 | 0.015 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 8 | `16x16` | - | 0.070 ± 0.000 | 0.029 ± 0.000 | 0.118 ± 0.000 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 8 | `2x2` | - | 0.061 ± 0.000 | 0.023 ± 0.000 | 0.107 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 8 | `32x32` | - | 0.117 ± 0.002 | 0.057 ± 0.000 | 0.150 ± 0.001 | 0.037 ± 0.002 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 8 | `4x4` | - | 0.062 ± 0.000 | 0.023 ± 0.000 | 0.109 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 8 | `8x8` | - | 0.065 ± 0.000 | 0.025 ± 0.000 | 0.110 ± 0.001 | 0.014 ± 0.000 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 8 | `16x16` | - | 0.019 ± 0.000 | 0.009 ± 0.000 | 0.031 ± 0.000 | 0.013 ± 0.001 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 8 | `2x2` | - | 0.018 ± 0.000 | 0.008 ± 0.000 | 0.028 ± 0.000 | 0.009 ± 0.001 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 8 | `32x32` | - | 0.031 ± 0.001 | 0.021 ± 0.000 | 0.046 ± 0.022 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 8 | `4x4` | - | 0.018 ± 0.000 | 0.008 ± 0.000 | 0.029 ± 0.000 | 0.009 ± 0.001 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 8 | `8x8` | - | 0.018 ± 0.000 | 0.009 ± 0.000 | 0.029 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 8 | `16x16` | - | 0.081 ± 0.000 | 0.041 ± 0.000 | 0.106 ± 0.001 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 8 | `2x2` | - | 0.065 ± 0.000 | 0.030 ± 0.000 | 0.096 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 8 | `32x32` | - | 0.155 ± 0.003 | 0.081 ± 0.001 | 0.142 ± 0.001 | 0.047 ± 0.021 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 8 | `4x4` | - | 0.068 ± 0.000 | 0.031 ± 0.000 | 0.095 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 8 | `8x8` | - | 0.072 ± 0.000 | 0.034 ± 0.000 | 0.096 ± 0.002 | 0.014 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 8 | `16x16` | - | 0.070 ± 0.000 | 0.041 ± 0.000 | 0.108 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 8 | `2x2` | - | 0.060 ± 0.000 | 0.030 ± 0.000 | 0.098 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 8 | `32x32` | - | 0.130 ± 0.001 | 0.082 ± 0.001 | 0.158 ± 0.003 | 0.047 ± 0.005 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 8 | `4x4` | - | 0.062 ± 0.000 | 0.031 ± 0.000 | 0.099 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 8 | `8x8` | - | 0.065 ± 0.000 | 0.034 ± 0.000 | 0.100 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 8 | `16x16,rhs=1` | - | 0.027 ± 0.000 | 0.029 ± 0.000 | 0.047 ± 0.000 | 0.014 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 8 | `2x2,rhs=1` | - | 0.025 ± 0.000 | 0.023 ± 0.000 | 0.043 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 8 | `32x32,rhs=1` | - | 0.031 ± 0.001 | 0.039 ± 0.000 | 0.054 ± 0.000 | 0.015 ± 0.001 | - | - |
| small | `grad_sum_solve_backward` | f64 | 8 | `4x4,rhs=1` | - | 0.025 ± 0.000 | 0.023 ± 0.000 | 0.045 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 8 | `8x8,rhs=1` | - | 0.026 ± 0.000 | 0.025 ± 0.000 | 0.045 ± 0.000 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 8 | `16x16,rhs=1` | - | 0.033 ± 0.000 | 0.019 ± 0.000 | 0.222 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 8 | `2x2,rhs=1` | - | 0.029 ± 0.000 | 0.016 ± 0.000 | 0.213 ± 0.002 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 8 | `32x32,rhs=1` | - | 0.040 ± 0.001 | 0.025 ± 0.000 | 0.231 ± 0.002 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 8 | `4x4,rhs=1` | - | 0.029 ± 0.000 | 0.015 ± 0.000 | 0.217 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 8 | `8x8,rhs=1` | - | 0.030 ± 0.000 | 0.017 ± 0.000 | 0.216 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 8 | `16x16,rhs=1` | - | 0.028 ± 0.000 | 0.019 ± 0.000 | 0.096 ± 0.001 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 8 | `2x2,rhs=1` | - | 0.026 ± 0.000 | 0.016 ± 0.000 | 0.092 ± 0.000 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 8 | `32x32,rhs=1` | - | 0.032 ± 0.000 | 0.026 ± 0.000 | 0.109 ± 0.001 | 0.014 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 8 | `4x4,rhs=1` | - | 0.025 ± 0.000 | 0.016 ± 0.000 | 0.092 ± 0.000 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 8 | `8x8,rhs=1` | - | 0.026 ± 0.000 | 0.017 ± 0.000 | 0.092 ± 0.001 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 8 | `16x16` | - | 0.054 ± 0.001 | 0.059 ± 0.000 | 0.071 ± 0.000 | 0.047 ± 0.001 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 8 | `2x2` | - | 0.022 ± 0.000 | 0.014 ± 0.000 | 0.031 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 8 | `32x32` | - | 0.158 ± 0.002 | 0.201 ± 0.003 | 0.181 ± 0.001 | 0.136 ± 0.002 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 8 | `4x4` | - | 0.025 ± 0.000 | 0.017 ± 0.000 | 0.035 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 8 | `8x8` | - | 0.031 ± 0.000 | 0.027 ± 0.000 | 0.044 ± 0.000 | 0.015 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 8 | `16x16` | - | 0.091 ± 0.000 | 0.060 ± 0.000 | 0.170 ± 0.004 | 0.046 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 8 | `2x2` | - | 0.027 ± 0.000 | 0.014 ± 0.000 | 0.120 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 8 | `32x32` | - | 0.297 ± 0.001 | 0.203 ± 0.004 | 0.302 ± 0.003 | 0.136 ± 0.001 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 8 | `4x4` | - | 0.031 ± 0.000 | 0.017 ± 0.000 | 0.124 ± 0.002 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 8 | `8x8` | - | 0.044 ± 0.000 | 0.027 ± 0.000 | 0.137 ± 0.001 | 0.015 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 8 | `16x16` | - | 0.054 ± 0.000 | 0.059 ± 0.000 | 0.118 ± 0.001 | 0.047 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 8 | `2x2` | - | 0.022 ± 0.000 | 0.014 ± 0.000 | 0.075 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 8 | `32x32` | - | 0.162 ± 0.005 | 0.201 ± 0.001 | 0.233 ± 0.003 | 0.135 ± 0.001 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 8 | `4x4` | - | 0.024 ± 0.000 | 0.017 ± 0.000 | 0.079 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 8 | `8x8` | - | 0.031 ± 0.000 | 0.027 ± 0.000 | 0.089 ± 0.001 | 0.015 ± 0.000 | - | - |
| small | `matmul` | f64 | 8 | `16x16` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `matmul` | f64 | 8 | `2x2` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.005 ± 0.000 | - | - |
| small | `matmul` | f64 | 8 | `32x32` | - | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| small | `matmul` | f64 | 8 | `4x4` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `matmul` | f64 | 8 | `64x64` | - | 0.007 ± 0.000 | 0.007 ± 0.000 | 0.015 ± 0.000 | 0.022 ± 0.004 | - | - |
| small | `matmul` | f64 | 8 | `8x8` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.007 ± 0.001 | - | - |
| small | `qr` | f64 | 8 | `16x16` | - | 0.009 ± 0.000 | 0.008 ± 0.000 | 0.010 ± 0.000 | 0.013 ± 0.000 | - | - |
| small | `qr` | f64 | 8 | `2x2` | - | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `qr` | f64 | 8 | `32x32` | - | 0.019 ± 0.000 | 0.018 ± 0.000 | 0.023 ± 0.000 | 0.024 ± 0.001 | - | - |
| small | `qr` | f64 | 8 | `4x4` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.008 ± 0.000 | - | - |
| small | `qr` | f64 | 8 | `8x8` | - | 0.006 ± 0.000 | 0.005 ± 0.000 | 0.006 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `solve` | f64 | 8 | `16x16,rhs=1` | - | 0.007 ± 0.000 | 0.006 ± 0.000 | 0.013 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `solve` | f64 | 8 | `16x16,rhs=4` | - | 0.007 ± 0.000 | 0.006 ± 0.000 | 0.013 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `solve` | f64 | 8 | `2x2,rhs=1` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.011 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `solve` | f64 | 8 | `2x2,rhs=4` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.011 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `solve` | f64 | 8 | `32x32,rhs=1` | - | 0.010 ± 0.000 | 0.008 ± 0.000 | 0.018 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `solve` | f64 | 8 | `32x32,rhs=4` | - | 0.010 ± 0.000 | 0.008 ± 0.000 | 0.021 ± 0.000 | 0.012 ± 0.003 | - | - |
| small | `solve` | f64 | 8 | `4x4,rhs=1` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.011 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `solve` | f64 | 8 | `4x4,rhs=4` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.011 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `solve` | f64 | 8 | `8x8,rhs=1` | - | 0.005 ± 0.000 | 0.005 ± 0.000 | 0.011 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `solve` | f64 | 8 | `8x8,rhs=4` | - | 0.006 ± 0.000 | 0.005 ± 0.000 | 0.012 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `svd` | f64 | 8 | `16x16` | - | 0.035 ± 0.000 | 0.035 ± 0.000 | 0.044 ± 0.000 | 0.048 ± 0.000 | - | - |
| small | `svd` | f64 | 8 | `2x2` | - | 0.006 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.010 ± 0.000 | - | - |
| small | `svd` | f64 | 8 | `32x32` | - | 0.130 ± 0.001 | 0.129 ± 0.001 | 0.149 ± 0.000 | 0.134 ± 0.000 | - | - |
| small | `svd` | f64 | 8 | `4x4` | - | 0.007 ± 0.000 | 0.007 ± 0.000 | 0.009 ± 0.000 | 0.012 ± 0.000 | - | - |
| small | `svd` | f64 | 8 | `8x8` | - | 0.013 ± 0.000 | 0.013 ± 0.000 | 0.017 ± 0.000 | 0.019 ± 0.000 | - | - |

### Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`16x16xbatch1024 (native batch layout)`): `tenferro-eager` is 27.7x faster than the slowest successful cell (`jax-cpu`, 0.816 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`16x16xbatch1024 (native batch layout)`): `tenferro-trace` is 25.8x faster than the slowest successful cell (`jax-cpu`, 0.816 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`16x16xbatch16 (native batch layout)`): `tenferro-eager` is 15.2x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`16x16xbatch16 (native batch layout)`): `tenferro-trace` is 13.7x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`16x16xbatch256 (native batch layout)`): `tenferro-eager` is 13.4x faster than the slowest successful cell (`jax-cpu`, 0.166 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`16x16xbatch256 (native batch layout)`): `tenferro-trace` is 13.0x faster than the slowest successful cell (`jax-cpu`, 0.166 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`16x16xbatch64 (native batch layout)`): `tenferro-eager` is 13.4x faster than the slowest successful cell (`jax-cpu`, 0.103 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`16x16xbatch64 (native batch layout)`): `tenferro-trace` is 12.4x faster than the slowest successful cell (`jax-cpu`, 0.103 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`2x2xbatch1024 (native batch layout)`): `tenferro-eager` is 28.4x faster than the slowest successful cell (`jax-cpu`, 0.098 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`2x2xbatch1024 (native batch layout)`): `tenferro-trace` is 24.8x faster than the slowest successful cell (`jax-cpu`, 0.098 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`2x2xbatch16 (native batch layout)`): `tenferro-eager` is 48.4x faster than the slowest successful cell (`jax-cpu`, 0.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`2x2xbatch16 (native batch layout)`): `tenferro-trace` is 34.6x faster than the slowest successful cell (`jax-cpu`, 0.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`2x2xbatch256 (native batch layout)`): `tenferro-eager` is 40.3x faster than the slowest successful cell (`jax-cpu`, 0.098 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`2x2xbatch256 (native batch layout)`): `tenferro-trace` is 31.1x faster than the slowest successful cell (`jax-cpu`, 0.098 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`2x2xbatch64 (native batch layout)`): `tenferro-eager` is 45.3x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`2x2xbatch64 (native batch layout)`): `tenferro-trace` is 33.0x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`4x4xbatch1024 (native batch layout)`): `tenferro-eager` is 21.4x faster than the slowest successful cell (`jax-cpu`, 0.184 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`4x4xbatch1024 (native batch layout)`): `tenferro-trace` is 20.1x faster than the slowest successful cell (`jax-cpu`, 0.184 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`4x4xbatch16 (native batch layout)`): `tenferro-eager` is 41.2x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`4x4xbatch16 (native batch layout)`): `tenferro-trace` is 31.5x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`4x4xbatch256 (native batch layout)`): `tenferro-eager` is 14.6x faster than the slowest successful cell (`jax-cpu`, 0.098 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`4x4xbatch256 (native batch layout)`): `tenferro-trace` is 13.8x faster than the slowest successful cell (`jax-cpu`, 0.098 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`4x4xbatch64 (native batch layout)`): `tenferro-eager` is 29.6x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`4x4xbatch64 (native batch layout)`): `tenferro-trace` is 24.3x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`8x8xbatch1024 (native batch layout)`): `tenferro-eager` is 14.4x faster than the slowest successful cell (`jax-cpu`, 0.292 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`8x8xbatch1024 (native batch layout)`): `tenferro-trace` is 14.3x faster than the slowest successful cell (`jax-cpu`, 0.292 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`8x8xbatch16 (native batch layout)`): `tenferro-eager` is 25.7x faster than the slowest successful cell (`jax-cpu`, 0.098 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`8x8xbatch16 (native batch layout)`): `tenferro-trace` is 21.6x faster than the slowest successful cell (`jax-cpu`, 0.098 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`8x8xbatch256 (native batch layout)`): `tenferro-eager` is 10.6x faster than the slowest successful cell (`jax-cpu`, 0.103 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`8x8xbatch256 (native batch layout)`): `tenferro-trace` is 10.0x faster than the slowest successful cell (`jax-cpu`, 0.103 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`8x8xbatch64 (native batch layout)`): `tenferro-eager` is 13.1x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`8x8xbatch64 (native batch layout)`): `tenferro-trace` is 11.9x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_svd` (f64, threads=8, shape=`8x8xbatch1024 (native batch layout)`): `tenferro-eager` is 10.7x faster than the slowest successful cell (`pytorch-cpu`, 12.239 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_svd` (f64, threads=8, shape=`8x8xbatch1024 (native batch layout)`): `tenferro-trace` is 10.7x faster than the slowest successful cell (`pytorch-cpu`, 12.239 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_svd` (f64, threads=8, shape=`8x8xbatch256 (native batch layout)`): `tenferro-eager` is 10.5x faster than the slowest successful cell (`pytorch-cpu`, 3.068 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_svd` (f64, threads=8, shape=`8x8xbatch256 (native batch layout)`): `tenferro-trace` is 10.6x faster than the slowest successful cell (`pytorch-cpu`, 3.068 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=8, shape=`16x16xbatch1024 (native batch layout)`): `tenferro-eager` is 29.2x faster than the slowest successful cell (`pytorch-cpu`, 6.317 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=8, shape=`16x16xbatch1024 (native batch layout)`): `tenferro-trace` is 54.0x faster than the slowest successful cell (`pytorch-cpu`, 6.317 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=8, shape=`16x16xbatch256 (native batch layout)`): `tenferro-eager` is 18.9x faster than the slowest successful cell (`pytorch-cpu`, 1.613 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=8, shape=`16x16xbatch256 (native batch layout)`): `tenferro-trace` is 31.9x faster than the slowest successful cell (`pytorch-cpu`, 1.613 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=8, shape=`16x16xbatch64 (native batch layout)`): `tenferro-trace` is 15.4x faster than the slowest successful cell (`pytorch-cpu`, 0.450 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=8, shape=`4x4xbatch1024 (native batch layout)`): `tenferro-eager` is 10.8x faster than the slowest successful cell (`jax-cpu`, 0.549 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=8, shape=`4x4xbatch1024 (native batch layout)`): `tenferro-trace` is 17.2x faster than the slowest successful cell (`jax-cpu`, 0.549 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=8, shape=`8x8xbatch1024 (native batch layout)`): `tenferro-eager` is 42.5x faster than the slowest successful cell (`pytorch-cpu`, 4.613 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=8, shape=`8x8xbatch1024 (native batch layout)`): `tenferro-trace` is 60.2x faster than the slowest successful cell (`pytorch-cpu`, 4.613 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=8, shape=`8x8xbatch256 (native batch layout)`): `tenferro-eager` is 23.0x faster than the slowest successful cell (`pytorch-cpu`, 1.220 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=8, shape=`8x8xbatch256 (native batch layout)`): `tenferro-trace` is 34.7x faster than the slowest successful cell (`pytorch-cpu`, 1.220 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=8, shape=`8x8xbatch64 (native batch layout)`): `tenferro-trace` is 13.7x faster than the slowest successful cell (`pytorch-cpu`, 0.359 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `large/solve` (f64, threads=8, shape=`64x64,rhs=64`): `pytorch-cpu` is 12.1x faster than the slowest successful cell (`jax-cpu`, 0.630 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `large/solve` (f64, threads=8, shape=`64x64,rhs=64`): `tenferro-eager` is 11.2x faster than the slowest successful cell (`jax-cpu`, 0.630 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `large/solve` (f64, threads=8, shape=`64x64,rhs=64`): `tenferro-trace` is 17.7x faster than the slowest successful cell (`jax-cpu`, 0.630 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=8, shape=`16x16`): `tenferro-eager` is 41.3x faster than the slowest successful cell (`jax-cpu`, 0.098 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=8, shape=`16x16`): `tenferro-trace` is 17.3x faster than the slowest successful cell (`jax-cpu`, 0.098 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=8, shape=`2x2`): `tenferro-eager` is 43.1x faster than the slowest successful cell (`jax-cpu`, 0.093 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=8, shape=`2x2`): `tenferro-trace` is 17.3x faster than the slowest successful cell (`jax-cpu`, 0.093 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=8, shape=`32x32`): `tenferro-eager` is 15.8x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=8, shape=`32x32`): `tenferro-trace` is 10.3x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=8, shape=`4x4`): `tenferro-eager` is 44.6x faster than the slowest successful cell (`jax-cpu`, 0.094 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=8, shape=`4x4`): `tenferro-trace` is 17.2x faster than the slowest successful cell (`jax-cpu`, 0.094 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=8, shape=`8x8`): `pytorch-cpu` is 10.1x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=8, shape=`8x8`): `tenferro-eager` is 43.1x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=8, shape=`8x8`): `tenferro-trace` is 17.4x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=8, shape=`16x16`): `jax-cpu` is 10.5x faster than the slowest successful cell (`pytorch-cpu`, 0.148 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=8, shape=`2x2`): `jax-cpu` is 14.8x faster than the slowest successful cell (`pytorch-cpu`, 0.136 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=8, shape=`4x4`): `jax-cpu` is 13.2x faster than the slowest successful cell (`pytorch-cpu`, 0.135 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=8, shape=`2x2`): `jax-cpu` is 11.7x faster than the slowest successful cell (`pytorch-cpu`, 0.107 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=8, shape=`4x4`): `jax-cpu` is 10.8x faster than the slowest successful cell (`pytorch-cpu`, 0.109 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=8, shape=`2x2`): `jax-cpu` is 10.8x faster than the slowest successful cell (`pytorch-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=8, shape=`2x2`): `jax-cpu` is 11.4x faster than the slowest successful cell (`pytorch-cpu`, 0.098 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=8, shape=`4x4`): `jax-cpu` is 10.0x faster than the slowest successful cell (`pytorch-cpu`, 0.099 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=8, shape=`16x16,rhs=1`): `jax-cpu` is 18.6x faster than the slowest successful cell (`pytorch-cpu`, 0.222 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=8, shape=`16x16,rhs=1`): `tenferro-trace` is 11.9x faster than the slowest successful cell (`pytorch-cpu`, 0.222 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=8, shape=`2x2,rhs=1`): `jax-cpu` is 23.6x faster than the slowest successful cell (`pytorch-cpu`, 0.213 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=8, shape=`2x2,rhs=1`): `tenferro-trace` is 13.7x faster than the slowest successful cell (`pytorch-cpu`, 0.213 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=8, shape=`32x32,rhs=1`): `jax-cpu` is 18.4x faster than the slowest successful cell (`pytorch-cpu`, 0.231 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=8, shape=`4x4,rhs=1`): `jax-cpu` is 23.5x faster than the slowest successful cell (`pytorch-cpu`, 0.217 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=8, shape=`4x4,rhs=1`): `tenferro-trace` is 14.3x faster than the slowest successful cell (`pytorch-cpu`, 0.217 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=8, shape=`8x8,rhs=1`): `jax-cpu` is 21.9x faster than the slowest successful cell (`pytorch-cpu`, 0.216 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=8, shape=`8x8,rhs=1`): `tenferro-trace` is 13.1x faster than the slowest successful cell (`pytorch-cpu`, 0.216 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_jvp` (f64, threads=8, shape=`2x2`): `jax-cpu` is 13.4x faster than the slowest successful cell (`pytorch-cpu`, 0.120 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_jvp` (f64, threads=8, shape=`4x4`): `jax-cpu` is 10.6x faster than the slowest successful cell (`pytorch-cpu`, 0.124 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

### Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

No cell exceeded the conservative physical bound by more than 10x.
