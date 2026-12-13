# CPU Benchmark Results

- Target profile: `evo2-zen5-16c`
- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`
- Benchmark commit: `dbd9363376bb7a02fe707553adf3a41af665ea6a`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/evo2-zen5-16c/cpu/einsum/20261212_121319/cpu_ops_report.md`.


- Suite: `cpu/cpu_ops`
- Target profile: `evo2-zen5-16c`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/evo2-zen5-16c/cpu/einsum/20261212_121319/run.yaml`
- Timestamp: `2026-12-12T03:13:19.578171+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one CPU ops run under `data/results/evo2-zen5-16c/cpu/einsum/20261212_121319`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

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
  - linked BLAS/LAPACK libs: `/home/shinaoka/work/tenferro-evo2-0.12/tenferro-benchmark/.venv/lib/python3.12/site-packages/torch/lib/libgomp.so.1`
- JAX: dot backend `xla_cpu`, version `0.10.1`, jaxlib `0.10.1`, default backend `cpu`, LAPACK provider `none_detected`


- CSV: `data/results/evo2-zen5-16c/cpu/einsum/20261212_121319/cpu_ops_t1_20261212_121319.csv`

### CPU Benchmark Items

Small rows use time/memory-bounded batches, normalized per operation. Tenferro eager/trace share a CPU execution scope outside timing. Eager primal and backward rows reuse a borrowed session entered before sampling. A backward row times the forward pass plus `EagerTensor::backward` run through that session's engine, one operation per sample; its gradients are checked against scalar references before timing, and accumulated gradients are cleared after every sample, outside timing. Raw JSONL records contain batch durations and operation counts.

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| batched | `batched_eigh` | f64 | 1 | `16x16xbatch1024 (native batch layout)` | - | 21.878 ± 0.016 | 21.926 ± 0.009 | 18.239 ± 0.018 | 22.528 ± 0.064 | - | - |
| batched | `batched_eigh` | f64 | 1 | `16x16xbatch16 (native batch layout)` | - | 0.335 ± 0.000 | 0.334 ± 0.000 | 0.274 ± 0.001 | 0.355 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 1 | `16x16xbatch256 (native batch layout)` | - | 5.469 ± 0.006 | 5.470 ± 0.018 | 4.566 ± 0.006 | 5.672 ± 0.021 | - | - |
| batched | `batched_eigh` | f64 | 1 | `16x16xbatch64 (native batch layout)` | - | 1.359 ± 0.001 | 1.365 ± 0.005 | 1.122 ± 0.002 | 1.412 ± 0.003 | - | - |
| batched | `batched_eigh` | f64 | 1 | `2x2xbatch1024 (native batch layout)` | - | 0.380 ± 0.001 | 0.380 ± 0.000 | 0.332 ± 0.001 | 0.274 ± 0.001 | - | - |
| batched | `batched_eigh` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.010 ± 0.000 | 0.009 ± 0.000 | 0.011 ± 0.000 | 0.011 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 1 | `2x2xbatch256 (native batch layout)` | - | 0.098 ± 0.000 | 0.097 ± 0.000 | 0.087 ± 0.000 | 0.071 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.028 ± 0.000 | 0.027 ± 0.000 | 0.026 ± 0.000 | 0.021 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 1 | `4x4xbatch1024 (native batch layout)` | - | 1.935 ± 0.003 | 1.934 ± 0.003 | 1.760 ± 0.001 | 1.729 ± 0.004 | - | - |
| batched | `batched_eigh` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.034 ± 0.000 | 0.033 ± 0.000 | 0.033 ± 0.000 | 0.034 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 1 | `4x4xbatch256 (native batch layout)` | - | 0.488 ± 0.000 | 0.486 ± 0.001 | 0.444 ± 0.000 | 0.435 ± 0.001 | - | - |
| batched | `batched_eigh` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.125 ± 0.000 | 0.124 ± 0.000 | 0.115 ± 0.000 | 0.110 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 1 | `8x8xbatch1024 (native batch layout)` | - | 5.882 ± 0.011 | 5.879 ± 0.003 | 5.284 ± 0.009 | 5.940 ± 0.005 | - | - |
| batched | `batched_eigh` | f64 | 1 | `8x8xbatch16 (native batch layout)` | - | 0.094 ± 0.000 | 0.093 ± 0.000 | 0.087 ± 0.000 | 0.096 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 1 | `8x8xbatch256 (native batch layout)` | - | 1.476 ± 0.001 | 1.486 ± 0.002 | 1.323 ± 0.001 | 1.479 ± 0.003 | - | - |
| batched | `batched_eigh` | f64 | 1 | `8x8xbatch64 (native batch layout)` | - | 0.372 ± 0.000 | 0.370 ± 0.000 | 0.334 ± 0.000 | 0.373 ± 0.000 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `16x16xbatch1024 (native batch layout)` | - | 0.216 ± 0.001 | 0.218 ± 0.002 | 0.673 ± 0.007 | 0.536 ± 0.004 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `16x16xbatch16 (native batch layout)` | - | 0.006 ± 0.000 | 0.006 ± 0.000 | 0.020 ± 0.000 | 0.101 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `16x16xbatch256 (native batch layout)` | - | 0.055 ± 0.000 | 0.053 ± 0.001 | 0.171 ± 0.001 | 0.147 ± 0.002 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `16x16xbatch64 (native batch layout)` | - | 0.016 ± 0.000 | 0.015 ± 0.000 | 0.050 ± 0.000 | 0.106 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `2x2xbatch1024 (native batch layout)` | - | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.029 ± 0.000 | 0.101 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.010 ± 0.000 | 0.098 ± 0.000 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `2x2xbatch256 (native batch layout)` | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.015 ± 0.000 | 0.101 ± 0.000 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.011 ± 0.000 | 0.100 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `4x4xbatch1024 (native batch layout)` | - | 0.020 ± 0.000 | 0.022 ± 0.000 | 0.108 ± 0.000 | 0.107 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.011 ± 0.000 | 0.101 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `4x4xbatch256 (native batch layout)` | - | 0.007 ± 0.000 | 0.008 ± 0.000 | 0.034 ± 0.000 | 0.102 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.016 ± 0.000 | 0.100 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `8x8xbatch1024 (native batch layout)` | - | 0.112 ± 0.000 | 0.107 ± 0.000 | 0.158 ± 0.001 | 0.140 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `8x8xbatch16 (native batch layout)` | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.012 ± 0.000 | 0.101 ± 0.000 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `8x8xbatch256 (native batch layout)` | - | 0.030 ± 0.000 | 0.029 ± 0.000 | 0.046 ± 0.000 | 0.105 ± 0.000 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `8x8xbatch64 (native batch layout)` | - | 0.010 ± 0.000 | 0.010 ± 0.000 | 0.019 ± 0.000 | 0.102 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 1 | `16x16xbatch1024 (native batch layout)` | - | 6.277 ± 0.011 | 6.243 ± 0.013 | 3.893 ± 0.024 | 5.536 ± 0.016 | - | - |
| batched | `batched_qr` | f64 | 1 | `16x16xbatch16 (native batch layout)` | - | 0.103 ± 0.000 | 0.101 ± 0.000 | 0.064 ± 0.000 | 0.089 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 1 | `16x16xbatch256 (native batch layout)` | - | 1.569 ± 0.003 | 1.585 ± 0.003 | 0.975 ± 0.004 | 1.406 ± 0.004 | - | - |
| batched | `batched_qr` | f64 | 1 | `16x16xbatch64 (native batch layout)` | - | 0.396 ± 0.001 | 0.396 ± 0.000 | 0.247 ± 0.001 | 0.343 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 1 | `2x2xbatch1024 (native batch layout)` | - | 0.217 ± 0.000 | 0.215 ± 0.000 | 0.162 ± 0.001 | 0.221 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.007 ± 0.000 | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.011 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 1 | `2x2xbatch256 (native batch layout)` | - | 0.057 ± 0.000 | 0.056 ± 0.000 | 0.044 ± 0.000 | 0.058 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.018 ± 0.000 | 0.016 ± 0.000 | 0.014 ± 0.000 | 0.021 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 1 | `4x4xbatch1024 (native batch layout)` | - | 0.544 ± 0.000 | 0.543 ± 0.001 | 0.446 ± 0.001 | 0.642 ± 0.001 | - | - |
| batched | `batched_qr` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.012 ± 0.000 | 0.012 ± 0.000 | 0.011 ± 0.000 | 0.017 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 1 | `4x4xbatch256 (native batch layout)` | - | 0.139 ± 0.000 | 0.138 ± 0.000 | 0.115 ± 0.000 | 0.163 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.038 ± 0.000 | 0.037 ± 0.000 | 0.032 ± 0.000 | 0.043 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 1 | `8x8xbatch1024 (native batch layout)` | - | 1.691 ± 0.004 | 1.707 ± 0.006 | 1.142 ± 0.002 | 1.884 ± 0.003 | - | - |
| batched | `batched_qr` | f64 | 1 | `8x8xbatch16 (native batch layout)` | - | 0.030 ± 0.000 | 0.030 ± 0.000 | 0.022 ± 0.000 | 0.032 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 1 | `8x8xbatch256 (native batch layout)` | - | 0.426 ± 0.001 | 0.423 ± 0.001 | 0.289 ± 0.000 | 0.456 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 1 | `8x8xbatch64 (native batch layout)` | - | 0.109 ± 0.000 | 0.111 ± 0.000 | 0.075 ± 0.000 | 0.117 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `16x16xbatch1024 (native batch layout),rhs=1` | - | 1.611 ± 0.002 | 1.561 ± 0.014 | 1.265 ± 0.002 | 1.896 ± 0.022 | - | - |
| batched | `batched_solve` | f64 | 1 | `16x16xbatch16 (native batch layout),rhs=1` | - | 0.030 ± 0.000 | 0.030 ± 0.000 | 0.032 ± 0.000 | 0.038 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `16x16xbatch256 (native batch layout),rhs=1` | - | 0.408 ± 0.001 | 0.396 ± 0.000 | 0.324 ± 0.001 | 0.475 ± 0.001 | - | - |
| batched | `batched_solve` | f64 | 1 | `16x16xbatch64 (native batch layout),rhs=1` | - | 0.106 ± 0.000 | 0.101 ± 0.000 | 0.090 ± 0.000 | 0.123 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `2x2xbatch1024 (native batch layout),rhs=1` | - | 0.149 ± 0.000 | 0.114 ± 0.000 | 0.070 ± 0.000 | 0.216 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.007 ± 0.000 | 0.007 ± 0.000 | 0.012 ± 0.000 | 0.010 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `2x2xbatch256 (native batch layout),rhs=1` | - | 0.041 ± 0.000 | 0.033 ± 0.000 | 0.027 ± 0.000 | 0.057 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.014 ± 0.000 | 0.013 ± 0.000 | 0.016 ± 0.000 | 0.017 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `4x4xbatch1024 (native batch layout),rhs=1` | - | 0.217 ± 0.003 | 0.188 ± 0.001 | 0.101 ± 0.000 | 0.315 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.008 ± 0.000 | 0.009 ± 0.000 | 0.014 ± 0.000 | 0.013 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `4x4xbatch256 (native batch layout),rhs=1` | - | 0.059 ± 0.001 | 0.051 ± 0.000 | 0.035 ± 0.000 | 0.082 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.018 ± 0.000 | 0.017 ± 0.000 | 0.018 ± 0.000 | 0.025 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `8x8xbatch1024 (native batch layout),rhs=1` | - | 0.598 ± 0.001 | 0.542 ± 0.001 | 0.361 ± 0.001 | 0.660 ± 0.001 | - | - |
| batched | `batched_solve` | f64 | 1 | `8x8xbatch16 (native batch layout),rhs=1` | - | 0.014 ± 0.000 | 0.014 ± 0.000 | 0.018 ± 0.000 | 0.015 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `8x8xbatch256 (native batch layout),rhs=1` | - | 0.153 ± 0.000 | 0.135 ± 0.000 | 0.100 ± 0.001 | 0.167 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `8x8xbatch64 (native batch layout),rhs=1` | - | 0.042 ± 0.000 | 0.039 ± 0.000 | 0.034 ± 0.000 | 0.047 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 1 | `16x16xbatch1024 (native batch layout)` | - | 37.296 ± 0.090 | 37.517 ± 0.103 | 40.068 ± 0.048 | 39.686 ± 0.178 | - | - |
| batched | `batched_svd` | f64 | 1 | `16x16xbatch16 (native batch layout)` | - | 0.584 ± 0.001 | 0.580 ± 0.000 | 0.614 ± 0.000 | 0.632 ± 0.001 | - | - |
| batched | `batched_svd` | f64 | 1 | `16x16xbatch256 (native batch layout)` | - | 9.382 ± 0.008 | 9.369 ± 0.004 | 10.034 ± 0.020 | 10.002 ± 0.009 | - | - |
| batched | `batched_svd` | f64 | 1 | `16x16xbatch64 (native batch layout)` | - | 2.356 ± 0.003 | 2.344 ± 0.003 | 2.490 ± 0.004 | 2.512 ± 0.003 | - | - |
| batched | `batched_svd` | f64 | 1 | `2x2xbatch1024 (native batch layout)` | - | 0.871 ± 0.003 | 0.873 ± 0.001 | 0.934 ± 0.001 | 1.036 ± 0.002 | - | - |
| batched | `batched_svd` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.018 ± 0.000 | 0.017 ± 0.000 | 0.021 ± 0.000 | 0.025 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 1 | `2x2xbatch256 (native batch layout)` | - | 0.225 ± 0.001 | 0.221 ± 0.000 | 0.238 ± 0.000 | 0.262 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.059 ± 0.000 | 0.058 ± 0.000 | 0.064 ± 0.000 | 0.074 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 1 | `4x4xbatch1024 (native batch layout)` | - | 3.082 ± 0.002 | 3.085 ± 0.005 | 3.603 ± 0.003 | 3.354 ± 0.012 | - | - |
| batched | `batched_svd` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.052 ± 0.000 | 0.051 ± 0.000 | 0.062 ± 0.000 | 0.062 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 1 | `4x4xbatch256 (native batch layout)` | - | 0.774 ± 0.001 | 0.773 ± 0.001 | 0.909 ± 0.003 | 0.842 ± 0.001 | - | - |
| batched | `batched_svd` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.197 ± 0.000 | 0.197 ± 0.000 | 0.230 ± 0.000 | 0.212 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 1 | `8x8xbatch1024 (native batch layout)` | - | 9.971 ± 0.019 | 9.985 ± 0.006 | 12.252 ± 0.018 | 10.874 ± 0.152 | - | - |
| batched | `batched_svd` | f64 | 1 | `8x8xbatch16 (native batch layout)` | - | 0.158 ± 0.000 | 0.158 ± 0.000 | 0.195 ± 0.000 | 0.171 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 1 | `8x8xbatch256 (native batch layout)` | - | 2.493 ± 0.003 | 2.497 ± 0.004 | 3.069 ± 0.003 | 2.697 ± 0.003 | - | - |
| batched | `batched_svd` | f64 | 1 | `8x8xbatch64 (native batch layout)` | - | 0.623 ± 0.001 | 0.624 ± 0.001 | 0.770 ± 0.001 | 0.678 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `16x16xbatch1024 (native batch layout)` | - | 0.839 ± 0.005 | 0.837 ± 0.001 | 6.418 ± 0.021 | 1.749 ± 0.014 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `16x16xbatch16 (native batch layout)` | - | 0.042 ± 0.000 | 0.022 ± 0.000 | 0.171 ± 0.001 | 0.029 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `16x16xbatch256 (native batch layout)` | - | 0.229 ± 0.003 | 0.212 ± 0.001 | 1.711 ± 0.008 | 0.413 ± 0.003 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `16x16xbatch64 (native batch layout)` | - | 0.081 ± 0.002 | 0.058 ± 0.000 | 0.470 ± 0.002 | 0.105 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `2x2xbatch1024 (native batch layout)` | - | 0.036 ± 0.001 | 0.015 ± 0.000 | 0.125 ± 0.000 | 0.018 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.029 ± 0.001 | 0.009 ± 0.000 | 0.067 ± 0.000 | 0.009 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `2x2xbatch256 (native batch layout)` | - | 0.031 ± 0.000 | 0.011 ± 0.000 | 0.082 ± 0.000 | 0.014 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.029 ± 0.000 | 0.010 ± 0.000 | 0.070 ± 0.000 | 0.013 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `4x4xbatch1024 (native batch layout)` | - | 0.099 ± 0.001 | 0.079 ± 0.001 | 0.370 ± 0.001 | 0.361 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.030 ± 0.001 | 0.010 ± 0.000 | 0.071 ± 0.000 | 0.013 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `4x4xbatch256 (native batch layout)` | - | 0.047 ± 0.001 | 0.027 ± 0.000 | 0.143 ± 0.000 | 0.093 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.033 ± 0.000 | 0.014 ± 0.000 | 0.086 ± 0.000 | 0.027 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `8x8xbatch1024 (native batch layout)` | - | 0.401 ± 0.002 | 0.367 ± 0.000 | 4.603 ± 0.044 | 0.613 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `8x8xbatch16 (native batch layout)` | - | 0.035 ± 0.001 | 0.015 ± 0.000 | 0.140 ± 0.000 | 0.014 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `8x8xbatch256 (native batch layout)` | - | 0.122 ± 0.001 | 0.097 ± 0.000 | 1.199 ± 0.011 | 0.155 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `8x8xbatch64 (native batch layout)` | - | 0.052 ± 0.000 | 0.032 ± 0.000 | 0.353 ± 0.002 | 0.042 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `16x16xbatch1024 (native batch layout),rhs=1` | - | 2.327 ± 0.005 | 5.912 ± 0.009 | 2.734 ± 0.097 | 3.195 ± 0.006 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `16x16xbatch16 (native batch layout),rhs=1` | - | 0.080 ± 0.001 | 0.117 ± 0.000 | 0.088 ± 0.001 | 0.061 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `16x16xbatch256 (native batch layout),rhs=1` | - | 0.618 ± 0.004 | 1.490 ± 0.001 | 0.689 ± 0.022 | 0.791 ± 0.002 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `16x16xbatch64 (native batch layout),rhs=1` | - | 0.188 ± 0.002 | 0.383 ± 0.002 | 0.206 ± 0.001 | 0.207 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `2x2xbatch1024 (native batch layout),rhs=1` | - | 0.289 ± 0.003 | 0.531 ± 0.000 | 0.148 ± 0.001 | 0.447 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.046 ± 0.001 | 0.036 ± 0.000 | 0.049 ± 0.000 | 0.018 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `2x2xbatch256 (native batch layout),rhs=1` | - | 0.104 ± 0.001 | 0.156 ± 0.002 | 0.073 ± 0.000 | 0.117 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.058 ± 0.001 | 0.060 ± 0.000 | 0.054 ± 0.000 | 0.034 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `4x4xbatch1024 (native batch layout),rhs=1` | - | 0.383 ± 0.004 | 0.778 ± 0.002 | 0.236 ± 0.000 | 0.640 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.048 ± 0.001 | 0.040 ± 0.000 | 0.051 ± 0.000 | 0.017 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `4x4xbatch256 (native batch layout),rhs=1` | - | 0.127 ± 0.001 | 0.215 ± 0.000 | 0.095 ± 0.000 | 0.165 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.064 ± 0.001 | 0.076 ± 0.000 | 0.060 ± 0.000 | 0.047 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `8x8xbatch1024 (native batch layout),rhs=1` | - | 0.885 ± 0.005 | 2.100 ± 0.009 | 0.841 ± 0.001 | 1.194 ± 0.003 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `8x8xbatch16 (native batch layout),rhs=1` | - | 0.057 ± 0.001 | 0.060 ± 0.000 | 0.060 ± 0.000 | 0.026 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `8x8xbatch256 (native batch layout),rhs=1` | - | 0.255 ± 0.003 | 0.540 ± 0.001 | 0.249 ± 0.001 | 0.303 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `8x8xbatch64 (native batch layout),rhs=1` | - | 0.096 ± 0.001 | 0.154 ± 0.000 | 0.098 ± 0.000 | 0.083 ± 0.000 | - | - |
| large | `eigh` | f64 | 1 | `1024x1024` | - | 140.333 ± 0.265 | 140.778 ± 0.119 | 258.735 ± 2.269 | 176.145 ± 0.250 | - | - |
| large | `eigh` | f64 | 1 | `128x128` | - | 1.236 ± 0.001 | 1.244 ± 0.003 | 1.237 ± 0.005 | 1.161 ± 0.003 | - | - |
| large | `eigh` | f64 | 1 | `256x256` | - | 5.296 ± 0.011 | 5.270 ± 0.009 | 6.557 ± 0.009 | 5.399 ± 0.032 | - | - |
| large | `eigh` | f64 | 1 | `512x512` | - | 26.090 ± 0.027 | 26.186 ± 0.024 | 41.467 ± 0.690 | 33.970 ± 0.022 | - | - |
| large | `eigh` | f64 | 1 | `64x64` | - | 0.271 ± 0.000 | 0.283 ± 0.001 | 0.268 ± 0.000 | 0.292 ± 0.000 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `1024x1024` | - | 353.440 ± 0.756 | 251.046 ± 0.553 | 446.774 ± 4.712 | 291.317 ± 0.582 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `256x256` | - | 11.672 ± 0.019 | 9.414 ± 0.020 | 9.390 ± 0.017 | 7.011 ± 0.050 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `512x512` | - | 59.878 ± 0.241 | 46.466 ± 0.404 | 69.106 ± 0.249 | 48.483 ± 0.125 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `1024x1024` | - | 222.216 ± 14.043 | 249.487 ± 0.287 | 320.992 ± 0.377 | 295.682 ± 3.243 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `256x256` | - | 6.309 ± 0.016 | 9.359 ± 0.016 | 7.588 ± 0.012 | 7.058 ± 0.024 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `512x512` | - | 34.369 ± 0.058 | 46.266 ± 0.078 | 51.417 ± 0.060 | 48.258 ± 0.242 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 1 | `1024x1024` | - | 273.751 ± 9.557 | 131.729 ± 0.067 | 604.182 ± 6.596 | 214.289 ± 0.654 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 1 | `256x256` | - | 5.285 ± 0.012 | 2.847 ± 0.002 | 9.245 ± 0.015 | 3.877 ± 0.008 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 1 | `512x512` | - | 36.677 ± 0.331 | 18.193 ± 0.097 | 86.801 ± 0.755 | 31.788 ± 0.041 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 1 | `1024x1024` | - | 288.790 ± 2.179 | 157.023 ± 0.285 | 299.863 ± 5.627 | 214.118 ± 72.377 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 1 | `256x256` | - | 4.869 ± 0.013 | 3.029 ± 0.021 | 4.917 ± 0.013 | 3.902 ± 0.027 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 1 | `512x512` | - | 36.687 ± 0.039 | 22.122 ± 0.120 | 44.101 ± 1.331 | 30.464 ± 0.050 | - | - |
| large | `grad_sum_matmul` | f64 | 1 | `1024x1024` | - | 24.031 ± 0.017 | 23.910 ± 0.027 | 61.474 ± 0.310 | 52.570 ± 0.316 | - | - |
| large | `grad_sum_matmul` | f64 | 1 | `128x128` | - | 0.058 ± 0.000 | 0.054 ± 0.000 | 0.124 ± 0.000 | 0.120 ± 0.000 | - | - |
| large | `grad_sum_matmul` | f64 | 1 | `256x256` | - | 0.395 ± 0.000 | 0.393 ± 0.001 | 0.874 ± 0.002 | 0.848 ± 0.001 | - | - |
| large | `grad_sum_matmul` | f64 | 1 | `512x512` | - | 2.981 ± 0.002 | 2.961 ± 0.001 | 8.038 ± 0.046 | 6.555 ± 0.012 | - | - |
| large | `grad_sum_matmul` | f64 | 1 | `64x64` | - | 0.015 ± 0.000 | 0.011 ± 0.000 | 0.021 ± 0.000 | 0.023 ± 0.000 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 1 | `1024x1024` | - | 88.242 ± 0.076 | 83.296 ± 0.187 | 174.252 ± 1.599 | 156.929 ± 0.185 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 1 | `128x128` | - | 0.192 ± 0.001 | 0.164 ± 0.000 | 0.399 ± 0.000 | 0.333 ± 0.000 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 1 | `256x256` | - | 1.239 ± 0.001 | 1.212 ± 0.063 | 2.611 ± 0.002 | 2.503 ± 0.005 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 1 | `512x512` | - | 10.765 ± 0.007 | 10.350 ± 0.006 | 22.722 ± 0.063 | 19.469 ± 0.016 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 1 | `64x64` | - | 0.052 ± 0.001 | 0.030 ± 0.000 | 0.081 ± 0.000 | 0.051 ± 0.000 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 1 | `1024x1024` | - | 416.224 ± 0.519 | 223.690 ± 1.039 | 391.397 ± 9.999 | 280.530 ± 2.041 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 1 | `256x256` | - | 7.526 ± 0.026 | 4.753 ± 0.045 | 6.991 ± 0.010 | 5.440 ± 0.019 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 1 | `512x512` | - | 56.576 ± 4.848 | 32.486 ± 0.018 | 63.778 ± 0.375 | 39.517 ± 0.038 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 1 | `1024x1024` | - | 371.401 ± 4.125 | 222.417 ± 0.304 | 382.648 ± 6.152 | 309.220 ± 5.601 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 1 | `256x256` | - | 5.860 ± 0.069 | 4.689 ± 0.036 | 7.031 ± 0.018 | 5.551 ± 0.020 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 1 | `512x512` | - | 47.799 ± 0.023 | 32.797 ± 0.128 | 64.637 ± 0.857 | 44.099 ± 0.034 | - | - |
| large | `grad_sum_solve_backward` | f64 | 1 | `1024x1024,rhs=1` | - | 12.773 ± 0.052 | 34.869 ± 0.135 | 34.661 ± 0.363 | 19.313 ± 0.067 | - | - |
| large | `grad_sum_solve_backward` | f64 | 1 | `128x128,rhs=1` | - | 0.124 ± 0.002 | 0.223 ± 0.000 | 0.168 ± 0.001 | 0.123 ± 0.001 | - | - |
| large | `grad_sum_solve_backward` | f64 | 1 | `256x256,rhs=1` | - | 0.405 ± 0.004 | 1.008 ± 0.002 | 0.736 ± 0.002 | 0.528 ± 0.001 | - | - |
| large | `grad_sum_solve_backward` | f64 | 1 | `512x512,rhs=1` | - | 1.968 ± 0.005 | 5.385 ± 0.017 | 6.115 ± 0.028 | 3.513 ± 0.011 | - | - |
| large | `grad_sum_solve_backward` | f64 | 1 | `64x64,rhs=1` | - | 0.064 ± 0.002 | 0.077 ± 0.000 | 0.072 ± 0.000 | 0.040 ± 0.000 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 1 | `1024x1024,rhs=1` | - | 25.243 ± 0.031 | 23.762 ± 0.020 | 41.131 ± 0.778 | 18.699 ± 0.021 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 1 | `256x256,rhs=1` | - | 0.756 ± 0.003 | 0.664 ± 0.003 | 0.896 ± 0.013 | 0.525 ± 0.001 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 1 | `512x512,rhs=1` | - | 3.713 ± 0.004 | 3.573 ± 0.012 | 6.096 ± 0.020 | 3.398 ± 0.009 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 1 | `1024x1024,rhs=1` | - | 12.406 ± 0.071 | 22.841 ± 0.028 | 67.651 ± 1.055 | 18.614 ± 0.009 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 1 | `256x256,rhs=1` | - | 0.411 ± 0.002 | 0.668 ± 0.003 | 1.311 ± 0.006 | 0.514 ± 0.001 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 1 | `512x512,rhs=1` | - | 1.966 ± 0.007 | 3.552 ± 0.004 | 9.866 ± 0.013 | 3.418 ± 0.035 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 1 | `1024x1024` | - | 405.852 ± 4.516 | 578.375 ± 3.152 | 682.374 ± 0.965 | 613.544 ± 6.942 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 1 | `128x128` | - | 2.009 ± 0.005 | 2.928 ± 0.004 | 2.682 ± 0.009 | 2.204 ± 0.005 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 1 | `256x256` | - | 10.002 ± 0.014 | 15.207 ± 0.027 | 14.383 ± 0.023 | 12.464 ± 0.010 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 1 | `512x512` | - | 60.816 ± 0.169 | 92.119 ± 0.116 | 114.810 ± 5.144 | 101.325 ± 1.050 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 1 | `64x64` | - | 0.529 ± 0.003 | 0.717 ± 0.001 | 0.573 ± 0.002 | 0.487 ± 0.001 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `1024x1024` | - | 766.203 ± 4.152 | 574.993 ± 1.481 | 870.750 ± 12.096 | 580.905 ± 1.717 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `256x256` | - | 19.304 ± 0.018 | 15.208 ± 0.038 | 17.116 ± 0.020 | 12.391 ± 0.037 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `512x512` | - | 124.669 ± 0.700 | 95.211 ± 0.375 | 136.546 ± 1.080 | 101.523 ± 2.467 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `1024x1024` | - | 407.503 ± 2.780 | 576.796 ± 2.242 | 664.171 ± 11.109 | 610.757 ± 7.551 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `256x256` | - | 10.073 ± 0.083 | 15.228 ± 0.026 | 14.304 ± 0.018 | 12.411 ± 0.009 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `512x512` | - | 64.399 ± 0.121 | 92.588 ± 0.124 | 116.097 ± 1.948 | 100.340 ± 1.258 | - | - |
| large | `matmul` | f64 | 1 | `1024x1024` | - | 23.994 ± 0.021 | 23.759 ± 0.026 | 57.823 ± 0.164 | 50.963 ± 0.066 | - | - |
| large | `matmul` | f64 | 1 | `128x128` | - | 0.052 ± 0.000 | 0.051 ± 0.000 | 0.138 ± 0.000 | 0.122 ± 0.001 | - | - |
| large | `matmul` | f64 | 1 | `256x256` | - | 0.385 ± 0.000 | 0.380 ± 0.000 | 0.936 ± 0.006 | 0.884 ± 0.003 | - | - |
| large | `matmul` | f64 | 1 | `512x512` | - | 2.948 ± 0.002 | 2.939 ± 0.002 | 8.006 ± 0.057 | 6.451 ± 0.010 | - | - |
| large | `matmul_rect` | f64 | 1 | `1024x256 * 256x1024` | - | 6.031 ± 0.008 | 5.979 ± 0.008 | 14.502 ± 0.026 | 12.722 ± 0.012 | - | - |
| large | `matmul_rect` | f64 | 1 | `256x1024 * 1024x256` | - | 1.498 ± 0.002 | 1.492 ± 0.003 | 3.439 ± 0.007 | 3.322 ± 0.007 | - | - |
| large | `qr` | f64 | 1 | `1024x1024` | - | 53.823 ± 0.040 | 53.897 ± 0.631 | 137.976 ± 0.646 | 96.862 ± 0.139 | - | - |
| large | `qr` | f64 | 1 | `128x128` | - | 0.319 ± 0.000 | 0.317 ± 0.001 | 0.543 ± 0.002 | 0.467 ± 0.001 | - | - |
| large | `qr` | f64 | 1 | `256x256` | - | 1.442 ± 0.002 | 1.437 ± 0.009 | 3.233 ± 0.018 | 2.153 ± 0.005 | - | - |
| large | `qr` | f64 | 1 | `512x512` | - | 8.713 ± 0.004 | 8.527 ± 0.007 | 24.823 ± 0.040 | 16.932 ± 0.028 | - | - |
| large | `qr` | f64 | 1 | `64x64` | - | 0.085 ± 0.000 | 0.085 ± 0.000 | 0.089 ± 0.000 | 0.076 ± 0.000 | - | - |
| large | `solve` | f64 | 1 | `1024x1024,rhs=1` | - | 10.860 ± 0.027 | 10.951 ± 0.275 | 33.993 ± 0.368 | 18.894 ± 0.031 | - | - |
| large | `solve` | f64 | 1 | `1024x1024,rhs=16` | - | 11.336 ± 0.011 | 11.145 ± 0.221 | 34.990 ± 0.790 | 19.489 ± 0.028 | - | - |
| large | `solve` | f64 | 1 | `1024x1024,rhs=64` | - | 13.045 ± 0.009 | 12.788 ± 0.208 | 38.739 ± 0.770 | 21.585 ± 0.054 | - | - |
| large | `solve` | f64 | 1 | `128x128,rhs=1` | - | 0.065 ± 0.000 | 0.063 ± 0.000 | 0.116 ± 0.000 | 0.103 ± 0.000 | - | - |
| large | `solve` | f64 | 1 | `128x128,rhs=16` | - | 0.080 ± 0.001 | 0.070 ± 0.001 | 0.151 ± 0.001 | 0.196 ± 0.004 | - | - |
| large | `solve` | f64 | 1 | `128x128,rhs=64` | - | 0.135 ± 0.000 | 0.101 ± 0.001 | 0.243 ± 0.001 | 0.289 ± 0.002 | - | - |
| large | `solve` | f64 | 1 | `256x256,rhs=1` | - | 0.303 ± 0.001 | 0.296 ± 0.001 | 0.667 ± 0.010 | 0.480 ± 0.002 | - | - |
| large | `solve` | f64 | 1 | `256x256,rhs=16` | - | 0.343 ± 0.002 | 0.370 ± 0.043 | 0.778 ± 0.009 | 0.623 ± 0.006 | - | - |
| large | `solve` | f64 | 1 | `256x256,rhs=64` | - | 0.514 ± 0.005 | 0.450 ± 0.058 | 1.070 ± 0.007 | 0.873 ± 0.006 | - | - |
| large | `solve` | f64 | 1 | `512x512,rhs=1` | - | 1.792 ± 0.007 | 1.679 ± 0.013 | 5.883 ± 0.007 | 3.370 ± 0.004 | - | - |
| large | `solve` | f64 | 1 | `512x512,rhs=16` | - | 1.962 ± 0.003 | 1.803 ± 0.039 | 6.305 ± 0.014 | 3.606 ± 0.013 | - | - |
| large | `solve` | f64 | 1 | `512x512,rhs=64` | - | 2.464 ± 0.002 | 2.298 ± 0.007 | 7.386 ± 0.024 | 4.317 ± 0.027 | - | - |
| large | `solve` | f64 | 1 | `64x64,rhs=1` | - | 0.020 ± 0.000 | 0.020 ± 0.000 | 0.035 ± 0.000 | 0.030 ± 0.000 | - | - |
| large | `solve` | f64 | 1 | `64x64,rhs=16` | - | 0.026 ± 0.000 | 0.022 ± 0.000 | 0.045 ± 0.000 | 0.050 ± 0.000 | - | - |
| large | `solve` | f64 | 1 | `64x64,rhs=64` | - | 0.048 ± 0.000 | 0.031 ± 0.000 | 0.077 ± 0.001 | 0.138 ± 0.001 | - | - |
| large | `svd` | f64 | 1 | `1024x1024` | - | 354.509 ± 4.766 | 340.805 ± 0.730 | 571.815 ± 2.135 | 465.013 ± 5.318 | - | - |
| large | `svd` | f64 | 1 | `128x128` | - | 1.859 ± 0.004 | 1.864 ± 0.004 | 2.376 ± 0.006 | 2.023 ± 0.004 | - | - |
| large | `svd` | f64 | 1 | `256x256` | - | 9.172 ± 0.022 | 9.171 ± 0.025 | 12.949 ± 0.020 | 10.754 ± 0.017 | - | - |
| large | `svd` | f64 | 1 | `512x512` | - | 57.771 ± 0.047 | 57.542 ± 0.072 | 95.069 ± 1.579 | 83.366 ± 0.045 | - | - |
| large | `svd` | f64 | 1 | `64x64` | - | 0.474 ± 0.000 | 0.474 ± 0.001 | 0.505 ± 0.002 | 0.452 ± 0.001 | - | - |
| small | `eigh` | f64 | 1 | `16x16` | - | 0.024 ± 0.000 | 0.023 ± 0.000 | 0.022 ± 0.000 | 0.030 ± 0.000 | - | - |
| small | `eigh` | f64 | 1 | `2x2` | - | 0.004 ± 0.000 | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `eigh` | f64 | 1 | `32x32` | - | 0.077 ± 0.000 | 0.076 ± 0.000 | 0.071 ± 0.000 | 0.082 ± 0.000 | - | - |
| small | `eigh` | f64 | 1 | `4x4` | - | 0.005 ± 0.000 | 0.005 ± 0.000 | 0.006 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `eigh` | f64 | 1 | `8x8` | - | 0.010 ± 0.000 | 0.009 ± 0.000 | 0.010 ± 0.000 | 0.013 ± 0.000 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 1 | `16x16` | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.010 ± 0.000 | 0.099 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 1 | `2x2` | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.009 ± 0.000 | 0.096 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 1 | `32x32` | - | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.013 ± 0.000 | 0.099 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 1 | `4x4` | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.009 ± 0.000 | 0.097 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 1 | `8x8` | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.010 ± 0.000 | 0.099 ± 0.001 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `16x16` | - | 0.128 ± 0.001 | 0.055 ± 0.000 | 0.101 ± 0.001 | 0.027 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `2x2` | - | 0.086 ± 0.000 | 0.019 ± 0.000 | 0.078 ± 0.001 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `32x32` | - | 0.244 ± 0.001 | 0.154 ± 0.000 | 0.163 ± 0.004 | 0.086 ± 0.001 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `4x4` | - | 0.089 ± 0.000 | 0.021 ± 0.000 | 0.081 ± 0.002 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `8x8` | - | 0.099 ± 0.001 | 0.029 ± 0.000 | 0.086 ± 0.002 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `16x16` | - | 0.059 ± 0.000 | 0.054 ± 0.000 | 0.086 ± 0.000 | 0.028 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `2x2` | - | 0.037 ± 0.000 | 0.018 ± 0.000 | 0.066 ± 0.001 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `32x32` | - | 0.118 ± 0.000 | 0.153 ± 0.000 | 0.141 ± 0.000 | 0.088 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `4x4` | - | 0.039 ± 0.000 | 0.021 ± 0.000 | 0.068 ± 0.000 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `8x8` | - | 0.043 ± 0.000 | 0.029 ± 0.000 | 0.072 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 1 | `16x16` | - | 0.236 ± 0.001 | 0.031 ± 0.000 | 0.138 ± 0.002 | 0.014 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 1 | `2x2` | - | 0.222 ± 0.001 | 0.024 ± 0.000 | 0.126 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 1 | `32x32` | - | 0.260 ± 0.000 | 0.047 ± 0.000 | 0.177 ± 0.003 | 0.025 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 1 | `4x4` | - | 0.224 ± 0.001 | 0.025 ± 0.000 | 0.125 ± 0.002 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 1 | `8x8` | - | 0.228 ± 0.001 | 0.027 ± 0.000 | 0.128 ± 0.001 | 0.014 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 1 | `16x16` | - | 0.102 ± 0.000 | 0.029 ± 0.000 | 0.108 ± 0.001 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 1 | `2x2` | - | 0.092 ± 0.001 | 0.022 ± 0.000 | 0.098 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 1 | `32x32` | - | 0.123 ± 0.001 | 0.046 ± 0.000 | 0.135 ± 0.001 | 0.026 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 1 | `4x4` | - | 0.093 ± 0.000 | 0.023 ± 0.000 | 0.100 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 1 | `8x8` | - | 0.096 ± 0.000 | 0.025 ± 0.000 | 0.102 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 1 | `16x16` | - | 0.029 ± 0.000 | 0.010 ± 0.000 | 0.030 ± 0.000 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 1 | `2x2` | - | 0.028 ± 0.001 | 0.009 ± 0.000 | 0.027 ± 0.000 | 0.008 ± 0.001 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 1 | `32x32` | - | 0.032 ± 0.000 | 0.013 ± 0.000 | 0.038 ± 0.000 | 0.014 ± 0.000 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 1 | `4x4` | - | 0.028 ± 0.001 | 0.009 ± 0.000 | 0.028 ± 0.000 | 0.009 ± 0.001 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 1 | `8x8` | - | 0.028 ± 0.000 | 0.009 ± 0.000 | 0.028 ± 0.000 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 1 | `16x16` | - | 0.264 ± 0.001 | 0.046 ± 0.000 | 0.100 ± 0.002 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 1 | `2x2` | - | 0.244 ± 0.001 | 0.031 ± 0.000 | 0.091 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 1 | `32x32` | - | 0.317 ± 0.000 | 0.085 ± 0.000 | 0.128 ± 0.001 | 0.034 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 1 | `4x4` | - | 0.246 ± 0.001 | 0.031 ± 0.000 | 0.091 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 1 | `8x8` | - | 0.250 ± 0.001 | 0.034 ± 0.000 | 0.093 ± 0.002 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 1 | `16x16` | - | 0.096 ± 0.001 | 0.045 ± 0.000 | 0.102 ± 0.001 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 1 | `2x2` | - | 0.084 ± 0.000 | 0.030 ± 0.000 | 0.093 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 1 | `32x32` | - | 0.128 ± 0.000 | 0.084 ± 0.000 | 0.129 ± 0.001 | 0.033 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 1 | `4x4` | - | 0.084 ± 0.001 | 0.031 ± 0.000 | 0.093 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 1 | `8x8` | - | 0.088 ± 0.001 | 0.034 ± 0.000 | 0.094 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 1 | `16x16,rhs=1` | - | 0.044 ± 0.000 | 0.034 ± 0.000 | 0.046 ± 0.000 | 0.014 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 1 | `2x2,rhs=1` | - | 0.041 ± 0.001 | 0.028 ± 0.000 | 0.042 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 1 | `32x32,rhs=1` | - | 0.049 ± 0.002 | 0.044 ± 0.000 | 0.052 ± 0.000 | 0.015 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 1 | `4x4,rhs=1` | - | 0.041 ± 0.001 | 0.028 ± 0.000 | 0.043 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 1 | `8x8,rhs=1` | - | 0.042 ± 0.000 | 0.030 ± 0.000 | 0.044 ± 0.000 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 1 | `16x16,rhs=1` | - | 0.074 ± 0.001 | 0.023 ± 0.000 | 0.215 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 1 | `2x2,rhs=1` | - | 0.069 ± 0.001 | 0.019 ± 0.000 | 0.207 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 1 | `32x32,rhs=1` | - | 0.082 ± 0.001 | 0.029 ± 0.000 | 0.225 ± 0.002 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 1 | `4x4,rhs=1` | - | 0.069 ± 0.001 | 0.020 ± 0.000 | 0.208 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 1 | `8x8,rhs=1` | - | 0.071 ± 0.000 | 0.020 ± 0.000 | 0.211 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 1 | `16x16,rhs=1` | - | 0.043 ± 0.000 | 0.022 ± 0.000 | 0.093 ± 0.001 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 1 | `2x2,rhs=1` | - | 0.041 ± 0.001 | 0.019 ± 0.000 | 0.089 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 1 | `32x32,rhs=1` | - | 0.048 ± 0.000 | 0.029 ± 0.000 | 0.105 ± 0.001 | 0.015 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 1 | `4x4,rhs=1` | - | 0.041 ± 0.001 | 0.019 ± 0.000 | 0.089 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 1 | `8x8,rhs=1` | - | 0.041 ± 0.000 | 0.020 ± 0.000 | 0.089 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 1 | `16x16` | - | 0.069 ± 0.001 | 0.063 ± 0.000 | 0.070 ± 0.000 | 0.045 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 1 | `2x2` | - | 0.032 ± 0.001 | 0.013 ± 0.000 | 0.030 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 1 | `32x32` | - | 0.167 ± 0.001 | 0.197 ± 0.000 | 0.168 ± 0.000 | 0.134 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 1 | `4x4` | - | 0.034 ± 0.000 | 0.016 ± 0.000 | 0.034 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 1 | `8x8` | - | 0.041 ± 0.001 | 0.027 ± 0.000 | 0.043 ± 0.000 | 0.015 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `16x16` | - | 0.143 ± 0.001 | 0.064 ± 0.000 | 0.168 ± 0.004 | 0.044 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `2x2` | - | 0.070 ± 0.001 | 0.014 ± 0.000 | 0.118 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `32x32` | - | 0.337 ± 0.001 | 0.198 ± 0.000 | 0.285 ± 0.003 | 0.133 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `4x4` | - | 0.075 ± 0.001 | 0.017 ± 0.000 | 0.121 ± 0.002 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `8x8` | - | 0.089 ± 0.001 | 0.028 ± 0.000 | 0.135 ± 0.001 | 0.015 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `16x16` | - | 0.072 ± 0.001 | 0.063 ± 0.000 | 0.114 ± 0.001 | 0.045 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `2x2` | - | 0.035 ± 0.001 | 0.013 ± 0.000 | 0.073 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `32x32` | - | 0.170 ± 0.000 | 0.196 ± 0.000 | 0.218 ± 0.004 | 0.134 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `4x4` | - | 0.038 ± 0.001 | 0.017 ± 0.000 | 0.076 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `8x8` | - | 0.045 ± 0.001 | 0.027 ± 0.000 | 0.086 ± 0.001 | 0.015 ± 0.000 | - | - |
| small | `matmul` | f64 | 1 | `16x16` | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `matmul` | f64 | 1 | `2x2` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `matmul` | f64 | 1 | `32x32` | - | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `matmul` | f64 | 1 | `4x4` | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.005 ± 0.000 | - | - |
| small | `matmul` | f64 | 1 | `64x64` | - | 0.009 ± 0.000 | 0.009 ± 0.000 | 0.023 ± 0.000 | 0.021 ± 0.000 | - | - |
| small | `matmul` | f64 | 1 | `8x8` | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `qr` | f64 | 1 | `16x16` | - | 0.010 ± 0.000 | 0.009 ± 0.000 | 0.008 ± 0.000 | 0.013 ± 0.000 | - | - |
| small | `qr` | f64 | 1 | `2x2` | - | 0.004 ± 0.000 | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `qr` | f64 | 1 | `32x32` | - | 0.026 ± 0.000 | 0.025 ± 0.000 | 0.020 ± 0.000 | 0.022 ± 0.000 | - | - |
| small | `qr` | f64 | 1 | `4x4` | - | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.008 ± 0.000 | - | - |
| small | `qr` | f64 | 1 | `8x8` | - | 0.005 ± 0.000 | 0.005 ± 0.000 | 0.005 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `16x16,rhs=1` | - | 0.007 ± 0.000 | 0.007 ± 0.000 | 0.012 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `16x16,rhs=4` | - | 0.007 ± 0.000 | 0.007 ± 0.000 | 0.013 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `2x2,rhs=1` | - | 0.005 ± 0.000 | 0.006 ± 0.000 | 0.011 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `2x2,rhs=4` | - | 0.005 ± 0.000 | 0.006 ± 0.000 | 0.011 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `32x32,rhs=1` | - | 0.010 ± 0.000 | 0.010 ± 0.000 | 0.018 ± 0.000 | 0.010 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `32x32,rhs=4` | - | 0.010 ± 0.000 | 0.010 ± 0.000 | 0.019 ± 0.000 | 0.012 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `4x4,rhs=1` | - | 0.005 ± 0.000 | 0.006 ± 0.000 | 0.011 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `4x4,rhs=4` | - | 0.005 ± 0.000 | 0.006 ± 0.000 | 0.011 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `8x8,rhs=1` | - | 0.005 ± 0.000 | 0.006 ± 0.000 | 0.011 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `8x8,rhs=4` | - | 0.006 ± 0.000 | 0.006 ± 0.000 | 0.011 ± 0.000 | 0.008 ± 0.000 | - | - |
| small | `svd` | f64 | 1 | `16x16` | - | 0.040 ± 0.000 | 0.039 ± 0.000 | 0.043 ± 0.000 | 0.049 ± 0.000 | - | - |
| small | `svd` | f64 | 1 | `2x2` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.010 ± 0.000 | - | - |
| small | `svd` | f64 | 1 | `32x32` | - | 0.134 ± 0.000 | 0.133 ± 0.000 | 0.139 ± 0.000 | 0.133 ± 0.000 | - | - |
| small | `svd` | f64 | 1 | `4x4` | - | 0.007 ± 0.000 | 0.006 ± 0.000 | 0.009 ± 0.000 | 0.012 ± 0.000 | - | - |
| small | `svd` | f64 | 1 | `8x8` | - | 0.014 ± 0.000 | 0.013 ± 0.000 | 0.017 ± 0.000 | 0.019 ± 0.000 | - | - |

### Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`16x16xbatch16 (native batch layout)`): `tenferro-eager` is 17.3x faster than the slowest successful cell (`jax-cpu`, 0.101 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`16x16xbatch16 (native batch layout)`): `tenferro-trace` is 16.6x faster than the slowest successful cell (`jax-cpu`, 0.101 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch1024 (native batch layout)`): `tenferro-eager` is 24.0x faster than the slowest successful cell (`jax-cpu`, 0.101 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch1024 (native batch layout)`): `tenferro-trace` is 24.2x faster than the slowest successful cell (`jax-cpu`, 0.101 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch16 (native batch layout)`): `tenferro-eager` is 37.2x faster than the slowest successful cell (`jax-cpu`, 0.098 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch16 (native batch layout)`): `tenferro-trace` is 32.6x faster than the slowest successful cell (`jax-cpu`, 0.098 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch256 (native batch layout)`): `tenferro-eager` is 32.0x faster than the slowest successful cell (`jax-cpu`, 0.101 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch256 (native batch layout)`): `tenferro-trace` is 29.8x faster than the slowest successful cell (`jax-cpu`, 0.101 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch64 (native batch layout)`): `tenferro-eager` is 34.7x faster than the slowest successful cell (`jax-cpu`, 0.100 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch64 (native batch layout)`): `tenferro-trace` is 31.1x faster than the slowest successful cell (`jax-cpu`, 0.100 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch16 (native batch layout)`): `tenferro-eager` is 32.7x faster than the slowest successful cell (`jax-cpu`, 0.101 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch16 (native batch layout)`): `tenferro-trace` is 29.3x faster than the slowest successful cell (`jax-cpu`, 0.101 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch256 (native batch layout)`): `tenferro-eager` is 14.3x faster than the slowest successful cell (`jax-cpu`, 0.102 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch256 (native batch layout)`): `tenferro-trace` is 13.1x faster than the slowest successful cell (`jax-cpu`, 0.102 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch64 (native batch layout)`): `tenferro-eager` is 25.9x faster than the slowest successful cell (`jax-cpu`, 0.100 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch64 (native batch layout)`): `tenferro-trace` is 23.2x faster than the slowest successful cell (`jax-cpu`, 0.100 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`8x8xbatch16 (native batch layout)`): `tenferro-eager` is 22.5x faster than the slowest successful cell (`jax-cpu`, 0.101 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`8x8xbatch16 (native batch layout)`): `tenferro-trace` is 20.9x faster than the slowest successful cell (`jax-cpu`, 0.101 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`8x8xbatch64 (native batch layout)`): `tenferro-eager` is 10.6x faster than the slowest successful cell (`jax-cpu`, 0.102 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`8x8xbatch64 (native batch layout)`): `tenferro-trace` is 10.5x faster than the slowest successful cell (`jax-cpu`, 0.102 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=1, shape=`8x8xbatch1024 (native batch layout)`): `tenferro-eager` is 11.5x faster than the slowest successful cell (`pytorch-cpu`, 4.603 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=1, shape=`8x8xbatch1024 (native batch layout)`): `tenferro-trace` is 12.5x faster than the slowest successful cell (`pytorch-cpu`, 4.603 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=1, shape=`8x8xbatch256 (native batch layout)`): `tenferro-trace` is 12.3x faster than the slowest successful cell (`pytorch-cpu`, 1.199 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=1, shape=`8x8xbatch64 (native batch layout)`): `tenferro-trace` is 11.1x faster than the slowest successful cell (`pytorch-cpu`, 0.353 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`16x16`): `tenferro-eager` is 31.4x faster than the slowest successful cell (`jax-cpu`, 0.099 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`16x16`): `tenferro-trace` is 15.9x faster than the slowest successful cell (`jax-cpu`, 0.099 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`2x2`): `pytorch-cpu` is 10.4x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`2x2`): `tenferro-eager` is 35.4x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`2x2`): `tenferro-trace` is 16.7x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`32x32`): `tenferro-eager` is 25.0x faster than the slowest successful cell (`jax-cpu`, 0.099 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`32x32`): `tenferro-trace` is 14.2x faster than the slowest successful cell (`jax-cpu`, 0.099 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`4x4`): `pytorch-cpu` is 10.4x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`4x4`): `tenferro-eager` is 34.5x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`4x4`): `tenferro-trace` is 16.3x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`8x8`): `pytorch-cpu` is 10.4x faster than the slowest successful cell (`jax-cpu`, 0.099 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`8x8`): `tenferro-eager` is 32.4x faster than the slowest successful cell (`jax-cpu`, 0.099 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`8x8`): `tenferro-trace` is 16.0x faster than the slowest successful cell (`jax-cpu`, 0.099 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_eigh_jvp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 10.5x faster than the slowest successful cell (`tenferro-eager`, 0.086 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=1, shape=`16x16`): `jax-cpu` is 16.7x faster than the slowest successful cell (`tenferro-eager`, 0.236 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 23.3x faster than the slowest successful cell (`tenferro-eager`, 0.222 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=1, shape=`32x32`): `jax-cpu` is 10.2x faster than the slowest successful cell (`tenferro-eager`, 0.260 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=1, shape=`4x4`): `jax-cpu` is 22.9x faster than the slowest successful cell (`tenferro-eager`, 0.224 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=1, shape=`8x8`): `jax-cpu` is 16.8x faster than the slowest successful cell (`tenferro-eager`, 0.228 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 10.3x faster than the slowest successful cell (`pytorch-cpu`, 0.098 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=1, shape=`16x16`): `jax-cpu` is 20.3x faster than the slowest successful cell (`tenferro-eager`, 0.264 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 26.7x faster than the slowest successful cell (`tenferro-eager`, 0.244 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=1, shape=`4x4`): `jax-cpu` is 24.8x faster than the slowest successful cell (`tenferro-eager`, 0.246 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=1, shape=`8x8`): `jax-cpu` is 20.7x faster than the slowest successful cell (`tenferro-eager`, 0.250 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 10.8x faster than the slowest successful cell (`pytorch-cpu`, 0.093 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`16x16,rhs=1`): `jax-cpu` is 17.8x faster than the slowest successful cell (`pytorch-cpu`, 0.215 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`2x2,rhs=1`): `jax-cpu` is 22.7x faster than the slowest successful cell (`pytorch-cpu`, 0.207 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`2x2,rhs=1`): `tenferro-trace` is 10.9x faster than the slowest successful cell (`pytorch-cpu`, 0.207 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`32x32,rhs=1`): `jax-cpu` is 17.8x faster than the slowest successful cell (`pytorch-cpu`, 0.225 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`4x4,rhs=1`): `jax-cpu` is 22.3x faster than the slowest successful cell (`pytorch-cpu`, 0.208 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`4x4,rhs=1`): `tenferro-trace` is 10.6x faster than the slowest successful cell (`pytorch-cpu`, 0.208 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`8x8,rhs=1`): `jax-cpu` is 21.1x faster than the slowest successful cell (`pytorch-cpu`, 0.211 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`8x8,rhs=1`): `tenferro-trace` is 10.5x faster than the slowest successful cell (`pytorch-cpu`, 0.211 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_jvp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 12.6x faster than the slowest successful cell (`pytorch-cpu`, 0.118 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_jvp` (f64, threads=1, shape=`4x4`): `jax-cpu` is 10.7x faster than the slowest successful cell (`pytorch-cpu`, 0.121 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

### Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

No cell exceeded the conservative physical bound by more than 10x.

## Threads: 4

Source report: `data/results/evo2-zen5-16c/cpu/einsum/20261212_130501/cpu_ops_report.md`.


- Suite: `cpu/cpu_ops`
- Target profile: `evo2-zen5-16c`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/evo2-zen5-16c/cpu/einsum/20261212_130501/run.yaml`
- Timestamp: `2026-12-12T04:05:01.781102+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one CPU ops run under `data/results/evo2-zen5-16c/cpu/einsum/20261212_130501`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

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
  - linked BLAS/LAPACK libs: `/home/shinaoka/work/tenferro-evo2-0.12/tenferro-benchmark/.venv/lib/python3.12/site-packages/torch/lib/libgomp.so.1`
- JAX: dot backend `xla_cpu`, version `0.10.1`, jaxlib `0.10.1`, default backend `cpu`, LAPACK provider `none_detected`


- CSV: `data/results/evo2-zen5-16c/cpu/einsum/20261212_130501/cpu_ops_t4_20261212_130501.csv`

### CPU Benchmark Items

Small rows use time/memory-bounded batches, normalized per operation. Tenferro eager/trace share a CPU execution scope outside timing. Eager primal and backward rows reuse a borrowed session entered before sampling. A backward row times the forward pass plus `EagerTensor::backward` run through that session's engine, one operation per sample; its gradients are checked against scalar references before timing, and accumulated gradients are cleared after every sample, outside timing. Raw JSONL records contain batch durations and operation counts.

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| batched | `batched_eigh` | f64 | 4 | `16x16xbatch1024 (native batch layout)` | - | 5.501 ± 0.005 | 5.517 ± 0.006 | 18.087 ± 0.040 | 6.400 ± 5.450 | - | - |
| batched | `batched_eigh` | f64 | 4 | `16x16xbatch16 (native batch layout)` | - | 0.091 ± 0.000 | 0.090 ± 0.000 | 0.272 ± 0.000 | 0.243 ± 0.004 | - | - |
| batched | `batched_eigh` | f64 | 4 | `16x16xbatch256 (native batch layout)` | - | 1.377 ± 0.002 | 1.376 ± 0.002 | 4.555 ± 0.005 | 2.990 ± 0.679 | - | - |
| batched | `batched_eigh` | f64 | 4 | `16x16xbatch64 (native batch layout)` | - | 0.344 ± 0.001 | 0.345 ± 0.000 | 1.119 ± 0.003 | 0.457 ± 0.008 | - | - |
| batched | `batched_eigh` | f64 | 4 | `2x2xbatch1024 (native batch layout)` | - | 0.384 ± 0.000 | 0.384 ± 0.001 | 0.334 ± 0.001 | 0.275 ± 0.001 | - | - |
| batched | `batched_eigh` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.011 ± 0.000 | 0.010 ± 0.000 | 0.011 ± 0.000 | 0.011 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 4 | `2x2xbatch256 (native batch layout)` | - | 0.100 ± 0.000 | 0.098 ± 0.000 | 0.088 ± 0.000 | 0.072 ± 0.001 | - | - |
| batched | `batched_eigh` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.028 ± 0.000 | 0.029 ± 0.000 | 0.026 ± 0.000 | 0.019 ± 0.001 | - | - |
| batched | `batched_eigh` | f64 | 4 | `4x4xbatch1024 (native batch layout)` | - | 0.499 ± 0.001 | 0.498 ± 0.001 | 1.731 ± 0.001 | 1.125 ± 0.009 | - | - |
| batched | `batched_eigh` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.034 ± 0.000 | 0.033 ± 0.000 | 0.033 ± 0.000 | 0.034 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 4 | `4x4xbatch256 (native batch layout)` | - | 0.488 ± 0.001 | 0.486 ± 0.001 | 0.438 ± 0.001 | 0.433 ± 0.001 | - | - |
| batched | `batched_eigh` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.125 ± 0.000 | 0.124 ± 0.000 | 0.113 ± 0.000 | 0.112 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 4 | `8x8xbatch1024 (native batch layout)` | - | 1.497 ± 0.001 | 1.501 ± 0.002 | 5.245 ± 0.005 | 1.857 ± 0.642 | - | - |
| batched | `batched_eigh` | f64 | 4 | `8x8xbatch16 (native batch layout)` | - | 0.094 ± 0.000 | 0.093 ± 0.000 | 0.087 ± 0.000 | 0.096 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 4 | `8x8xbatch256 (native batch layout)` | - | 0.381 ± 0.001 | 0.382 ± 0.001 | 1.315 ± 0.001 | 0.551 ± 0.009 | - | - |
| batched | `batched_eigh` | f64 | 4 | `8x8xbatch64 (native batch layout)` | - | 0.101 ± 0.000 | 0.100 ± 0.000 | 0.332 ± 0.000 | 0.373 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `16x16xbatch1024 (native batch layout)` | - | 0.058 ± 0.000 | 0.061 ± 0.000 | 0.215 ± 0.003 | 0.821 ± 0.009 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `16x16xbatch16 (native batch layout)` | - | 0.007 ± 0.000 | 0.008 ± 0.000 | 0.014 ± 0.000 | 0.101 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `16x16xbatch256 (native batch layout)` | - | 0.019 ± 0.000 | 0.019 ± 0.000 | 0.055 ± 0.001 | 0.164 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `16x16xbatch64 (native batch layout)` | - | 0.010 ± 0.000 | 0.010 ± 0.000 | 0.023 ± 0.000 | 0.106 ± 0.000 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `2x2xbatch1024 (native batch layout)` | - | 0.005 ± 0.000 | 0.005 ± 0.000 | 0.029 ± 0.000 | 0.100 ± 0.000 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.010 ± 0.000 | 0.098 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `2x2xbatch256 (native batch layout)` | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.014 ± 0.000 | 0.100 ± 0.000 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.011 ± 0.000 | 0.100 ± 0.000 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `4x4xbatch1024 (native batch layout)` | - | 0.012 ± 0.000 | 0.012 ± 0.000 | 0.043 ± 0.000 | 0.180 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.011 ± 0.000 | 0.100 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `4x4xbatch256 (native batch layout)` | - | 0.008 ± 0.000 | 0.008 ± 0.000 | 0.034 ± 0.000 | 0.102 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.016 ± 0.000 | 0.100 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `8x8xbatch1024 (native batch layout)` | - | 0.035 ± 0.000 | 0.034 ± 0.000 | 0.051 ± 0.001 | 0.303 ± 0.003 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `8x8xbatch16 (native batch layout)` | - | 0.005 ± 0.000 | 0.005 ± 0.000 | 0.011 ± 0.000 | 0.100 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `8x8xbatch256 (native batch layout)` | - | 0.014 ± 0.000 | 0.014 ± 0.000 | 0.022 ± 0.000 | 0.107 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `8x8xbatch64 (native batch layout)` | - | 0.008 ± 0.000 | 0.009 ± 0.000 | 0.014 ± 0.000 | 0.100 ± 0.001 | - | - |
| batched | `batched_qr` | f64 | 4 | `16x16xbatch1024 (native batch layout)` | - | 1.592 ± 0.020 | 1.600 ± 0.004 | 3.655 ± 0.015 | 2.182 ± 0.750 | - | - |
| batched | `batched_qr` | f64 | 4 | `16x16xbatch16 (native batch layout)` | - | 0.033 ± 0.000 | 0.032 ± 0.000 | 0.064 ± 0.000 | 0.090 ± 0.001 | - | - |
| batched | `batched_qr` | f64 | 4 | `16x16xbatch256 (native batch layout)` | - | 0.411 ± 0.001 | 0.405 ± 0.001 | 0.935 ± 0.002 | 0.721 ± 0.035 | - | - |
| batched | `batched_qr` | f64 | 4 | `16x16xbatch64 (native batch layout)` | - | 0.108 ± 0.000 | 0.107 ± 0.000 | 0.242 ± 0.001 | 0.243 ± 0.004 | - | - |
| batched | `batched_qr` | f64 | 4 | `2x2xbatch1024 (native batch layout)` | - | 0.216 ± 0.001 | 0.216 ± 0.000 | 0.138 ± 0.000 | 0.220 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.008 ± 0.000 | 0.007 ± 0.000 | 0.007 ± 0.000 | 0.010 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 4 | `2x2xbatch256 (native batch layout)` | - | 0.057 ± 0.000 | 0.057 ± 0.000 | 0.038 ± 0.000 | 0.059 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.018 ± 0.000 | 0.017 ± 0.000 | 0.013 ± 0.000 | 0.021 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 4 | `4x4xbatch1024 (native batch layout)` | - | 0.152 ± 0.000 | 0.147 ± 0.001 | 0.417 ± 0.001 | 0.643 ± 0.001 | - | - |
| batched | `batched_qr` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.013 ± 0.000 | 0.012 ± 0.000 | 0.011 ± 0.000 | 0.017 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 4 | `4x4xbatch256 (native batch layout)` | - | 0.140 ± 0.000 | 0.140 ± 0.000 | 0.108 ± 0.000 | 0.164 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.039 ± 0.000 | 0.037 ± 0.000 | 0.031 ± 0.000 | 0.044 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 4 | `8x8xbatch1024 (native batch layout)` | - | 0.439 ± 0.001 | 0.443 ± 0.001 | 1.079 ± 0.003 | 0.818 ± 0.033 | - | - |
| batched | `batched_qr` | f64 | 4 | `8x8xbatch16 (native batch layout)` | - | 0.031 ± 0.000 | 0.030 ± 0.000 | 0.022 ± 0.000 | 0.033 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 4 | `8x8xbatch256 (native batch layout)` | - | 0.116 ± 0.000 | 0.115 ± 0.000 | 0.279 ± 0.000 | 0.455 ± 0.001 | - | - |
| batched | `batched_qr` | f64 | 4 | `8x8xbatch64 (native batch layout)` | - | 0.110 ± 0.000 | 0.110 ± 0.000 | 0.074 ± 0.000 | 0.117 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 4 | `16x16xbatch1024 (native batch layout),rhs=1` | - | 0.418 ± 0.004 | 0.473 ± 0.003 | 0.592 ± 0.003 | 1.180 ± 0.229 | - | - |
| batched | `batched_solve` | f64 | 4 | `16x16xbatch16 (native batch layout),rhs=1` | - | 0.031 ± 0.000 | 0.031 ± 0.000 | 0.024 ± 0.000 | 0.039 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 4 | `16x16xbatch256 (native batch layout),rhs=1` | - | 0.111 ± 0.000 | 0.133 ± 0.001 | 0.167 ± 0.001 | 0.366 ± 0.010 | - | - |
| batched | `batched_solve` | f64 | 4 | `16x16xbatch64 (native batch layout),rhs=1` | - | 0.036 ± 0.000 | 0.042 ± 0.000 | 0.055 ± 0.000 | 0.132 ± 0.003 | - | - |
| batched | `batched_solve` | f64 | 4 | `2x2xbatch1024 (native batch layout),rhs=1` | - | 0.149 ± 0.000 | 0.115 ± 0.001 | 0.056 ± 0.000 | 0.221 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 4 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.008 ± 0.000 | 0.008 ± 0.000 | 0.013 ± 0.000 | 0.010 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 4 | `2x2xbatch256 (native batch layout),rhs=1` | - | 0.042 ± 0.000 | 0.034 ± 0.000 | 0.024 ± 0.000 | 0.060 ± 0.001 | - | - |
| batched | `batched_solve` | f64 | 4 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.014 ± 0.000 | 0.013 ± 0.000 | 0.016 ± 0.000 | 0.017 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 4 | `4x4xbatch1024 (native batch layout),rhs=1` | - | 0.065 ± 0.001 | 0.083 ± 0.000 | 0.079 ± 0.000 | 0.320 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 4 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.009 ± 0.000 | 0.010 ± 0.000 | 0.015 ± 0.000 | 0.013 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 4 | `4x4xbatch256 (native batch layout),rhs=1` | - | 0.060 ± 0.000 | 0.052 ± 0.000 | 0.030 ± 0.000 | 0.085 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 4 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.019 ± 0.000 | 0.018 ± 0.000 | 0.018 ± 0.000 | 0.026 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 4 | `8x8xbatch1024 (native batch layout),rhs=1` | - | 0.162 ± 0.004 | 0.184 ± 0.001 | 0.224 ± 0.000 | 0.616 ± 0.013 | - | - |
| batched | `batched_solve` | f64 | 4 | `8x8xbatch16 (native batch layout),rhs=1` | - | 0.015 ± 0.000 | 0.015 ± 0.000 | 0.017 ± 0.000 | 0.014 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 4 | `8x8xbatch256 (native batch layout),rhs=1` | - | 0.047 ± 0.000 | 0.053 ± 0.000 | 0.071 ± 0.000 | 0.169 ± 0.002 | - | - |
| batched | `batched_solve` | f64 | 4 | `8x8xbatch64 (native batch layout),rhs=1` | - | 0.044 ± 0.002 | 0.040 ± 0.000 | 0.028 ± 0.000 | 0.048 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 4 | `16x16xbatch1024 (native batch layout)` | - | 9.446 ± 0.014 | 9.480 ± 0.006 | 39.884 ± 0.066 | 10.303 ± 9.663 | - | - |
| batched | `batched_svd` | f64 | 4 | `16x16xbatch16 (native batch layout)` | - | 0.154 ± 0.001 | 0.152 ± 0.000 | 0.612 ± 0.001 | 0.236 ± 0.005 | - | - |
| batched | `batched_svd` | f64 | 4 | `16x16xbatch256 (native batch layout)` | - | 2.378 ± 0.003 | 2.375 ± 0.001 | 10.035 ± 0.012 | 5.083 ± 0.021 | - | - |
| batched | `batched_svd` | f64 | 4 | `16x16xbatch64 (native batch layout)` | - | 0.598 ± 0.000 | 0.599 ± 0.001 | 2.490 ± 0.004 | 0.719 ± 0.009 | - | - |
| batched | `batched_svd` | f64 | 4 | `2x2xbatch1024 (native batch layout)` | - | 0.888 ± 0.003 | 0.887 ± 0.005 | 0.869 ± 0.001 | 1.045 ± 0.002 | - | - |
| batched | `batched_svd` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.019 ± 0.000 | 0.018 ± 0.000 | 0.020 ± 0.000 | 0.025 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 4 | `2x2xbatch256 (native batch layout)` | - | 0.225 ± 0.000 | 0.223 ± 0.001 | 0.223 ± 0.000 | 0.264 ± 0.001 | - | - |
| batched | `batched_svd` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.060 ± 0.000 | 0.059 ± 0.000 | 0.061 ± 0.000 | 0.074 ± 0.001 | - | - |
| batched | `batched_svd` | f64 | 4 | `4x4xbatch1024 (native batch layout)` | - | 0.788 ± 0.002 | 0.789 ± 0.002 | 3.552 ± 0.006 | 1.103 ± 0.007 | - | - |
| batched | `batched_svd` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.052 ± 0.000 | 0.051 ± 0.000 | 0.061 ± 0.000 | 0.062 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 4 | `4x4xbatch256 (native batch layout)` | - | 0.774 ± 0.001 | 0.772 ± 0.001 | 0.895 ± 0.002 | 0.843 ± 0.003 | - | - |
| batched | `batched_svd` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.198 ± 0.000 | 0.198 ± 0.000 | 0.227 ± 0.000 | 0.213 ± 0.001 | - | - |
| batched | `batched_svd` | f64 | 4 | `8x8xbatch1024 (native batch layout)` | - | 2.527 ± 0.004 | 2.524 ± 0.003 | 12.178 ± 0.025 | 5.442 ± 0.040 | - | - |
| batched | `batched_svd` | f64 | 4 | `8x8xbatch16 (native batch layout)` | - | 0.158 ± 0.001 | 0.158 ± 0.000 | 0.195 ± 0.000 | 0.172 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 4 | `8x8xbatch256 (native batch layout)` | - | 0.642 ± 0.001 | 0.639 ± 0.001 | 3.049 ± 0.008 | 0.753 ± 0.007 | - | - |
| batched | `batched_svd` | f64 | 4 | `8x8xbatch64 (native batch layout)` | - | 0.166 ± 0.000 | 0.165 ± 0.000 | 0.764 ± 0.001 | 0.468 ± 0.003 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `16x16xbatch1024 (native batch layout)` | - | 0.310 ± 0.003 | 0.230 ± 0.002 | 6.521 ± 0.032 | 1.970 ± 0.047 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `16x16xbatch16 (native batch layout)` | - | 0.049 ± 0.001 | 0.025 ± 0.000 | 0.169 ± 0.002 | 0.035 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `16x16xbatch256 (native batch layout)` | - | 0.116 ± 0.001 | 0.075 ± 0.000 | 1.668 ± 0.009 | 0.488 ± 0.006 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `16x16xbatch64 (native batch layout)` | - | 0.068 ± 0.001 | 0.036 ± 0.000 | 0.453 ± 0.002 | 0.123 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `2x2xbatch1024 (native batch layout)` | - | 0.037 ± 0.000 | 0.016 ± 0.000 | 0.126 ± 0.000 | 0.016 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.030 ± 0.001 | 0.010 ± 0.000 | 0.068 ± 0.000 | 0.009 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `2x2xbatch256 (native batch layout)` | - | 0.032 ± 0.000 | 0.012 ± 0.000 | 0.083 ± 0.000 | 0.014 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.031 ± 0.001 | 0.011 ± 0.000 | 0.071 ± 0.000 | 0.010 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `4x4xbatch1024 (native batch layout)` | - | 0.073 ± 0.001 | 0.041 ± 0.000 | 0.171 ± 0.002 | 0.526 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.032 ± 0.001 | 0.011 ± 0.000 | 0.072 ± 0.000 | 0.014 ± 0.002 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `4x4xbatch256 (native batch layout)` | - | 0.048 ± 0.000 | 0.028 ± 0.000 | 0.143 ± 0.000 | 0.135 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.035 ± 0.001 | 0.015 ± 0.000 | 0.087 ± 0.001 | 0.037 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `8x8xbatch1024 (native batch layout)` | - | 0.162 ± 0.001 | 0.116 ± 0.000 | 4.685 ± 0.019 | 0.886 ± 0.024 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `8x8xbatch16 (native batch layout)` | - | 0.036 ± 0.001 | 0.016 ± 0.000 | 0.142 ± 0.000 | 0.018 ± 0.002 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `8x8xbatch256 (native batch layout)` | - | 0.079 ± 0.001 | 0.047 ± 0.000 | 1.264 ± 0.006 | 0.212 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `8x8xbatch64 (native batch layout)` | - | 0.051 ± 0.001 | 0.028 ± 0.000 | 0.357 ± 0.001 | 0.057 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `16x16xbatch1024 (native batch layout),rhs=1` | - | 0.786 ± 0.003 | 1.832 ± 0.003 | 1.135 ± 0.009 | 2.698 ± 0.293 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `16x16xbatch16 (native batch layout),rhs=1` | - | 0.085 ± 0.001 | 0.123 ± 0.000 | 0.082 ± 0.000 | 0.063 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `16x16xbatch256 (native batch layout),rhs=1` | - | 0.247 ± 0.001 | 0.514 ± 0.004 | 0.375 ± 0.001 | 0.693 ± 0.009 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `16x16xbatch64 (native batch layout),rhs=1` | - | 0.139 ± 0.001 | 0.225 ± 0.001 | 0.172 ± 0.001 | 0.216 ± 0.005 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `2x2xbatch1024 (native batch layout),rhs=1` | - | 0.294 ± 0.002 | 0.533 ± 0.001 | 0.135 ± 0.001 | 0.455 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.049 ± 0.001 | 0.041 ± 0.000 | 0.051 ± 0.000 | 0.018 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `2x2xbatch256 (native batch layout),rhs=1` | - | 0.108 ± 0.001 | 0.159 ± 0.000 | 0.072 ± 0.000 | 0.120 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.061 ± 0.001 | 0.065 ± 0.000 | 0.056 ± 0.000 | 0.035 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `4x4xbatch1024 (native batch layout),rhs=1` | - | 0.281 ± 0.002 | 0.477 ± 0.001 | 0.214 ± 0.001 | 0.649 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.052 ± 0.001 | 0.045 ± 0.000 | 0.053 ± 0.000 | 0.016 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `4x4xbatch256 (native batch layout),rhs=1` | - | 0.131 ± 0.001 | 0.221 ± 0.000 | 0.092 ± 0.000 | 0.170 ± 0.003 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.067 ± 0.001 | 0.080 ± 0.000 | 0.061 ± 0.000 | 0.049 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `8x8xbatch1024 (native batch layout),rhs=1` | - | 0.331 ± 0.004 | 0.705 ± 0.003 | 0.553 ± 0.002 | 1.159 ± 0.041 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `8x8xbatch16 (native batch layout),rhs=1` | - | 0.059 ± 0.001 | 0.065 ± 0.000 | 0.061 ± 0.000 | 0.027 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `8x8xbatch256 (native batch layout),rhs=1` | - | 0.179 ± 0.001 | 0.308 ± 0.001 | 0.222 ± 0.001 | 0.306 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `8x8xbatch64 (native batch layout),rhs=1` | - | 0.101 ± 0.002 | 0.160 ± 0.001 | 0.094 ± 0.000 | 0.086 ± 0.001 | - | - |
| large | `eigh` | f64 | 4 | `1024x1024` | - | 64.758 ± 0.063 | 63.959 ± 0.077 | 83.764 ± 1.281 | 100.370 ± 1.651 | - | - |
| large | `eigh` | f64 | 4 | `128x128` | - | 1.236 ± 0.002 | 1.240 ± 0.002 | 0.723 ± 0.002 | 1.173 ± 0.005 | - | - |
| large | `eigh` | f64 | 4 | `256x256` | - | 5.300 ± 0.031 | 5.640 ± 0.017 | 3.101 ± 0.006 | 4.884 ± 0.247 | - | - |
| large | `eigh` | f64 | 4 | `512x512` | - | 13.194 ± 0.013 | 13.129 ± 0.010 | 13.981 ± 0.030 | 24.798 ± 1.754 | - | - |
| large | `eigh` | f64 | 4 | `64x64` | - | 0.267 ± 0.000 | 0.273 ± 0.001 | 0.192 ± 0.001 | 0.293 ± 0.001 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `1024x1024` | - | 154.806 ± 0.300 | 123.305 ± 0.929 | 144.432 ± 3.854 | 125.685 ± 2.767 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `256x256` | - | 11.342 ± 0.052 | 9.029 ± 0.145 | 4.041 ± 0.026 | 5.128 ± 0.108 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `512x512` | - | 27.749 ± 0.021 | 26.292 ± 0.063 | 22.326 ± 0.032 | 26.168 ± 0.180 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `1024x1024` | - | 87.581 ± 4.043 | 122.720 ± 0.682 | 102.144 ± 0.980 | 128.815 ± 2.517 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `256x256` | - | 5.843 ± 0.016 | 9.176 ± 0.032 | 3.473 ± 0.009 | 5.159 ± 0.016 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `512x512` | - | 14.947 ± 0.016 | 26.189 ± 0.030 | 17.881 ± 0.403 | 26.600 ± 0.057 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 4 | `1024x1024` | - | 85.540 ± 3.738 | 43.983 ± 0.072 | 186.948 ± 1.690 | 57.099 ± 1.837 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 4 | `256x256` | - | 2.599 ± 0.019 | 1.611 ± 0.004 | 3.755 ± 0.056 | 1.327 ± 0.026 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 4 | `512x512` | - | 12.842 ± 0.055 | 7.479 ± 0.025 | 29.995 ± 0.184 | 9.344 ± 0.232 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 4 | `1024x1024` | - | 86.022 ± 0.662 | 49.120 ± 0.081 | 85.345 ± 0.953 | 59.276 ± 0.551 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 4 | `256x256` | - | 2.192 ± 0.004 | 1.669 ± 0.012 | 1.812 ± 0.009 | 1.360 ± 0.043 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 4 | `512x512` | - | 11.873 ± 0.048 | 8.199 ± 0.009 | 12.555 ± 0.037 | 9.066 ± 0.143 | - | - |
| large | `grad_sum_matmul` | f64 | 4 | `1024x1024` | - | 6.283 ± 0.013 | 6.279 ± 0.009 | 19.446 ± 0.034 | 13.924 ± 0.569 | - | - |
| large | `grad_sum_matmul` | f64 | 4 | `128x128` | - | 0.032 ± 0.000 | 0.028 ± 0.000 | 0.051 ± 0.001 | 0.066 ± 0.003 | - | - |
| large | `grad_sum_matmul` | f64 | 4 | `256x256` | - | 0.133 ± 0.001 | 0.129 ± 0.002 | 0.273 ± 0.002 | 0.296 ± 0.005 | - | - |
| large | `grad_sum_matmul` | f64 | 4 | `512x512` | - | 0.811 ± 0.003 | 0.808 ± 0.002 | 3.183 ± 0.010 | 1.842 ± 0.028 | - | - |
| large | `grad_sum_matmul` | f64 | 4 | `64x64` | - | 0.017 ± 0.000 | 0.013 ± 0.000 | 0.016 ± 0.000 | 0.023 ± 0.003 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 4 | `1024x1024` | - | 22.503 ± 0.028 | 21.509 ± 0.032 | 52.400 ± 0.064 | 40.086 ± 0.150 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 4 | `128x128` | - | 0.118 ± 0.002 | 0.081 ± 0.000 | 0.174 ± 0.000 | 0.151 ± 0.004 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 4 | `256x256` | - | 0.436 ± 0.005 | 0.386 ± 0.003 | 0.849 ± 0.002 | 0.741 ± 0.013 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 4 | `512x512` | - | 2.894 ± 0.013 | 2.754 ± 0.021 | 8.115 ± 0.026 | 5.812 ± 0.435 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 4 | `64x64` | - | 0.060 ± 0.001 | 0.037 ± 0.000 | 0.063 ± 0.000 | 0.052 ± 0.000 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 4 | `1024x1024` | - | 132.557 ± 1.476 | 74.324 ± 0.067 | 122.102 ± 1.419 | 99.461 ± 1.809 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 4 | `256x256` | - | 3.532 ± 0.008 | 2.388 ± 0.012 | 2.821 ± 0.007 | 2.687 ± 0.048 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 4 | `512x512` | - | 19.583 ± 0.049 | 12.520 ± 0.013 | 20.048 ± 0.043 | 17.757 ± 0.266 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 4 | `1024x1024` | - | 107.546 ± 0.398 | 72.884 ± 0.112 | 125.195 ± 2.386 | 102.588 ± 1.338 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 4 | `256x256` | - | 2.519 ± 0.009 | 2.366 ± 0.010 | 3.033 ± 0.045 | 2.821 ± 0.028 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 4 | `512x512` | - | 15.434 ± 0.017 | 12.604 ± 0.185 | 22.512 ± 0.111 | 18.617 ± 0.236 | - | - |
| large | `grad_sum_solve_backward` | f64 | 4 | `1024x1024,rhs=1` | - | 5.057 ± 0.025 | 13.769 ± 0.017 | 9.263 ± 0.022 | 8.323 ± 0.752 | - | - |
| large | `grad_sum_solve_backward` | f64 | 4 | `128x128,rhs=1` | - | 0.142 ± 0.002 | 0.257 ± 0.001 | 0.171 ± 0.001 | 0.127 ± 0.001 | - | - |
| large | `grad_sum_solve_backward` | f64 | 4 | `256x256,rhs=1` | - | 0.343 ± 0.004 | 0.785 ± 0.013 | 0.366 ± 0.002 | 0.445 ± 0.019 | - | - |
| large | `grad_sum_solve_backward` | f64 | 4 | `512x512,rhs=1` | - | 1.031 ± 0.005 | 2.835 ± 0.009 | 1.907 ± 0.009 | 2.198 ± 0.252 | - | - |
| large | `grad_sum_solve_backward` | f64 | 4 | `64x64,rhs=1` | - | 0.075 ± 0.001 | 0.098 ± 0.001 | 0.074 ± 0.000 | 0.041 ± 0.001 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 4 | `1024x1024,rhs=1` | - | 10.567 ± 0.098 | 9.355 ± 0.023 | 9.056 ± 0.036 | 7.717 ± 0.080 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 4 | `256x256,rhs=1` | - | 0.604 ± 0.003 | 0.501 ± 0.003 | 0.515 ± 0.015 | 0.367 ± 0.005 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 4 | `512x512,rhs=1` | - | 2.015 ± 0.042 | 1.867 ± 0.005 | 1.921 ± 0.029 | 1.766 ± 0.044 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 4 | `1024x1024,rhs=1` | - | 5.282 ± 0.087 | 8.990 ± 0.021 | 15.064 ± 0.045 | 7.462 ± 0.033 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 4 | `256x256,rhs=1` | - | 0.339 ± 0.002 | 0.503 ± 0.006 | 0.584 ± 0.015 | 0.387 ± 0.007 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 4 | `512x512,rhs=1` | - | 1.076 ± 0.036 | 1.871 ± 0.006 | 2.880 ± 0.021 | 1.787 ± 0.044 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 4 | `1024x1024` | - | 159.069 ± 0.467 | 244.440 ± 0.993 | 306.277 ± 8.578 | 352.348 ± 4.808 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 4 | `128x128` | - | 1.980 ± 0.006 | 2.997 ± 0.107 | 2.166 ± 0.008 | 2.238 ± 0.013 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 4 | `256x256` | - | 9.626 ± 0.032 | 14.838 ± 0.041 | 10.126 ± 0.021 | 10.219 ± 0.058 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 4 | `512x512` | - | 28.579 ± 0.056 | 46.152 ± 0.071 | 63.833 ± 1.241 | 78.772 ± 0.788 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 4 | `64x64` | - | 0.538 ± 0.005 | 0.744 ± 0.014 | 0.536 ± 0.002 | 0.499 ± 0.005 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `1024x1024` | - | 298.613 ± 0.652 | 230.510 ± 1.772 | 339.896 ± 4.576 | 340.207 ± 12.409 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `256x256` | - | 19.147 ± 0.032 | 14.844 ± 0.034 | 10.919 ± 0.051 | 10.269 ± 0.147 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `512x512` | - | 56.250 ± 0.072 | 46.318 ± 0.105 | 64.249 ± 1.641 | 72.659 ± 0.551 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `1024x1024` | - | 160.352 ± 0.288 | 243.994 ± 1.231 | 308.757 ± 11.355 | 338.493 ± 4.036 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `256x256` | - | 9.760 ± 0.027 | 14.902 ± 0.012 | 10.187 ± 0.027 | 10.264 ± 0.126 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `512x512` | - | 28.897 ± 0.046 | 46.207 ± 0.051 | 64.466 ± 0.393 | 74.145 ± 0.692 | - | - |
| large | `matmul` | f64 | 4 | `1024x1024` | - | 6.230 ± 0.009 | 6.237 ± 0.014 | 17.739 ± 0.033 | 13.182 ± 0.360 | - | - |
| large | `matmul` | f64 | 4 | `128x128` | - | 0.025 ± 0.000 | 0.025 ± 0.000 | 0.054 ± 0.000 | 0.059 ± 0.020 | - | - |
| large | `matmul` | f64 | 4 | `256x256` | - | 0.119 ± 0.001 | 0.119 ± 0.001 | 0.287 ± 0.001 | 0.268 ± 0.022 | - | - |
| large | `matmul` | f64 | 4 | `512x512` | - | 0.792 ± 0.003 | 0.789 ± 0.004 | 3.082 ± 0.018 | 1.744 ± 0.041 | - | - |
| large | `matmul_rect` | f64 | 4 | `1024x256 * 256x1024` | - | 1.560 ± 0.004 | 1.561 ± 0.004 | 4.468 ± 0.008 | 3.506 ± 0.175 | - | - |
| large | `matmul_rect` | f64 | 4 | `256x1024 * 1024x256` | - | 0.441 ± 0.003 | 0.446 ± 0.002 | 0.993 ± 0.003 | 0.965 ± 0.037 | - | - |
| large | `qr` | f64 | 4 | `1024x1024` | - | 19.832 ± 0.027 | 19.539 ± 0.144 | 46.453 ± 0.561 | 51.319 ± 0.109 | - | - |
| large | `qr` | f64 | 4 | `128x128` | - | 0.321 ± 0.000 | 0.322 ± 0.001 | 0.325 ± 0.001 | 0.537 ± 0.001 | - | - |
| large | `qr` | f64 | 4 | `256x256` | - | 0.835 ± 0.002 | 0.816 ± 0.003 | 1.432 ± 0.009 | 1.880 ± 0.181 | - | - |
| large | `qr` | f64 | 4 | `512x512` | - | 3.758 ± 0.015 | 3.755 ± 0.012 | 9.637 ± 0.030 | 11.067 ± 0.073 | - | - |
| large | `qr` | f64 | 4 | `64x64` | - | 0.089 ± 0.000 | 0.085 ± 0.000 | 0.093 ± 0.000 | 0.077 ± 0.001 | - | - |
| large | `solve` | f64 | 4 | `1024x1024,rhs=1` | - | 4.387 ± 0.006 | 4.141 ± 0.158 | 8.513 ± 0.014 | 7.577 ± 0.434 | - | - |
| large | `solve` | f64 | 4 | `1024x1024,rhs=16` | - | 4.801 ± 0.012 | 4.309 ± 0.173 | 9.424 ± 0.032 | 8.202 ± 0.723 | - | - |
| large | `solve` | f64 | 4 | `1024x1024,rhs=64` | - | 5.783 ± 0.008 | 5.306 ± 0.131 | 10.293 ± 0.076 | 9.309 ± 0.896 | - | - |
| large | `solve` | f64 | 4 | `128x128,rhs=1` | - | 0.068 ± 0.000 | 0.072 ± 0.000 | 0.117 ± 0.000 | 0.106 ± 0.001 | - | - |
| large | `solve` | f64 | 4 | `128x128,rhs=16` | - | 0.087 ± 0.001 | 0.081 ± 0.001 | 0.138 ± 0.002 | 0.183 ± 0.015 | - | - |
| large | `solve` | f64 | 4 | `128x128,rhs=64` | - | 0.138 ± 0.002 | 0.110 ± 0.002 | 0.172 ± 0.001 | 0.212 ± 0.002 | - | - |
| large | `solve` | f64 | 4 | `256x256,rhs=1` | - | 0.245 ± 0.001 | 0.237 ± 0.002 | 0.274 ± 0.002 | 0.437 ± 0.107 | - | - |
| large | `solve` | f64 | 4 | `256x256,rhs=16` | - | 0.290 ± 0.003 | 0.248 ± 0.016 | 0.336 ± 0.005 | 0.473 ± 0.008 | - | - |
| large | `solve` | f64 | 4 | `256x256,rhs=64` | - | 0.427 ± 0.004 | 0.354 ± 0.013 | 0.435 ± 0.009 | 0.566 ± 0.050 | - | - |
| large | `solve` | f64 | 4 | `512x512,rhs=1` | - | 0.984 ± 0.005 | 0.851 ± 0.006 | 1.664 ± 0.009 | 1.961 ± 0.092 | - | - |
| large | `solve` | f64 | 4 | `512x512,rhs=16` | - | 1.131 ± 0.005 | 0.975 ± 0.054 | 1.915 ± 0.015 | 2.063 ± 0.054 | - | - |
| large | `solve` | f64 | 4 | `512x512,rhs=64` | - | 1.583 ± 0.005 | 1.330 ± 0.013 | 2.239 ± 0.007 | 2.318 ± 0.070 | - | - |
| large | `solve` | f64 | 4 | `64x64,rhs=1` | - | 0.026 ± 0.000 | 0.026 ± 0.000 | 0.035 ± 0.000 | 0.031 ± 0.001 | - | - |
| large | `solve` | f64 | 4 | `64x64,rhs=16` | - | 0.032 ± 0.000 | 0.028 ± 0.000 | 0.044 ± 0.000 | 0.042 ± 0.003 | - | - |
| large | `solve` | f64 | 4 | `64x64,rhs=64` | - | 0.056 ± 0.001 | 0.040 ± 0.000 | 0.056 ± 0.001 | 0.106 ± 0.006 | - | - |
| large | `svd` | f64 | 4 | `1024x1024` | - | 145.740 ± 1.006 | 135.330 ± 0.244 | 238.186 ± 3.795 | 307.167 ± 3.122 | - | - |
| large | `svd` | f64 | 4 | `128x128` | - | 1.864 ± 0.003 | 1.873 ± 0.002 | 1.937 ± 0.003 | 2.093 ± 0.013 | - | - |
| large | `svd` | f64 | 4 | `256x256` | - | 9.166 ± 0.026 | 9.165 ± 0.024 | 9.421 ± 0.014 | 9.707 ± 0.039 | - | - |
| large | `svd` | f64 | 4 | `512x512` | - | 26.493 ± 0.036 | 26.527 ± 0.031 | 47.507 ± 0.089 | 69.985 ± 1.853 | - | - |
| large | `svd` | f64 | 4 | `64x64` | - | 0.473 ± 0.001 | 0.473 ± 0.003 | 0.472 ± 0.001 | 0.465 ± 0.002 | - | - |
| small | `eigh` | f64 | 4 | `16x16` | - | 0.024 ± 0.000 | 0.023 ± 0.000 | 0.022 ± 0.000 | 0.030 ± 0.000 | - | - |
| small | `eigh` | f64 | 4 | `2x2` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `eigh` | f64 | 4 | `32x32` | - | 0.077 ± 0.000 | 0.077 ± 0.000 | 0.074 ± 0.000 | 0.085 ± 0.002 | - | - |
| small | `eigh` | f64 | 4 | `4x4` | - | 0.006 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `eigh` | f64 | 4 | `8x8` | - | 0.010 ± 0.000 | 0.009 ± 0.000 | 0.010 ± 0.000 | 0.013 ± 0.000 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 4 | `16x16` | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.010 ± 0.000 | 0.099 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 4 | `2x2` | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.009 ± 0.000 | 0.097 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 4 | `32x32` | - | 0.007 ± 0.000 | 0.010 ± 0.000 | 0.013 ± 0.000 | 0.100 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 4 | `4x4` | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.009 ± 0.000 | 0.097 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 4 | `8x8` | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.010 ± 0.000 | 0.099 ± 0.001 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `16x16` | - | 0.133 ± 0.001 | 0.058 ± 0.000 | 0.102 ± 0.001 | 0.028 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `2x2` | - | 0.092 ± 0.000 | 0.022 ± 0.000 | 0.079 ± 0.001 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `32x32` | - | 0.273 ± 0.003 | 0.163 ± 0.002 | 0.169 ± 0.003 | 0.088 ± 0.001 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `4x4` | - | 0.096 ± 0.001 | 0.025 ± 0.000 | 0.081 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `8x8` | - | 0.105 ± 0.000 | 0.032 ± 0.000 | 0.085 ± 0.001 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `16x16` | - | 0.062 ± 0.000 | 0.057 ± 0.000 | 0.087 ± 0.001 | 0.029 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `2x2` | - | 0.040 ± 0.001 | 0.022 ± 0.000 | 0.067 ± 0.001 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `32x32` | - | 0.134 ± 0.001 | 0.162 ± 0.002 | 0.146 ± 0.000 | 0.089 ± 0.001 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `4x4` | - | 0.042 ± 0.000 | 0.024 ± 0.000 | 0.069 ± 0.000 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `8x8` | - | 0.047 ± 0.000 | 0.032 ± 0.000 | 0.073 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 4 | `16x16` | - | 0.249 ± 0.001 | 0.035 ± 0.000 | 0.146 ± 0.002 | 0.014 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 4 | `2x2` | - | 0.235 ± 0.002 | 0.029 ± 0.000 | 0.132 ± 0.002 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 4 | `32x32` | - | 0.316 ± 0.008 | 0.061 ± 0.000 | 0.183 ± 0.003 | 0.023 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 4 | `4x4` | - | 0.237 ± 0.002 | 0.029 ± 0.000 | 0.132 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 4 | `8x8` | - | 0.242 ± 0.001 | 0.031 ± 0.000 | 0.134 ± 0.001 | 0.015 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 4 | `16x16` | - | 0.113 ± 0.000 | 0.033 ± 0.000 | 0.116 ± 0.001 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 4 | `2x2` | - | 0.104 ± 0.001 | 0.026 ± 0.000 | 0.106 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 4 | `32x32` | - | 0.166 ± 0.004 | 0.059 ± 0.000 | 0.139 ± 0.001 | 0.023 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 4 | `4x4` | - | 0.105 ± 0.000 | 0.026 ± 0.000 | 0.107 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 4 | `8x8` | - | 0.109 ± 0.001 | 0.029 ± 0.000 | 0.108 ± 0.001 | 0.014 ± 0.000 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 4 | `16x16` | - | 0.031 ± 0.000 | 0.011 ± 0.000 | 0.031 ± 0.000 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 4 | `2x2` | - | 0.029 ± 0.001 | 0.010 ± 0.000 | 0.028 ± 0.000 | 0.008 ± 0.001 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 4 | `32x32` | - | 0.043 ± 0.001 | 0.023 ± 0.000 | 0.040 ± 0.000 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 4 | `4x4` | - | 0.029 ± 0.001 | 0.010 ± 0.000 | 0.029 ± 0.000 | 0.009 ± 0.001 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 4 | `8x8` | - | 0.030 ± 0.000 | 0.011 ± 0.000 | 0.029 ± 0.000 | 0.009 ± 0.001 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 4 | `16x16` | - | 0.280 ± 0.001 | 0.051 ± 0.000 | 0.105 ± 0.001 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 4 | `2x2` | - | 0.259 ± 0.001 | 0.036 ± 0.000 | 0.094 ± 0.002 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 4 | `32x32` | - | 0.376 ± 0.005 | 0.102 ± 0.001 | 0.133 ± 0.001 | 0.035 ± 0.005 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 4 | `4x4` | - | 0.260 ± 0.001 | 0.037 ± 0.000 | 0.094 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 4 | `8x8` | - | 0.265 ± 0.002 | 0.040 ± 0.000 | 0.096 ± 0.001 | 0.014 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 4 | `16x16` | - | 0.107 ± 0.001 | 0.050 ± 0.000 | 0.107 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 4 | `2x2` | - | 0.094 ± 0.001 | 0.035 ± 0.000 | 0.097 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 4 | `32x32` | - | 0.175 ± 0.002 | 0.100 ± 0.001 | 0.134 ± 0.001 | 0.034 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 4 | `4x4` | - | 0.095 ± 0.001 | 0.036 ± 0.000 | 0.098 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 4 | `8x8` | - | 0.098 ± 0.001 | 0.039 ± 0.000 | 0.099 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 4 | `16x16,rhs=1` | - | 0.046 ± 0.001 | 0.039 ± 0.000 | 0.047 ± 0.000 | 0.014 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 4 | `2x2,rhs=1` | - | 0.044 ± 0.001 | 0.033 ± 0.000 | 0.043 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 4 | `32x32,rhs=1` | - | 0.051 ± 0.001 | 0.049 ± 0.000 | 0.054 ± 0.000 | 0.015 ± 0.001 | - | - |
| small | `grad_sum_solve_backward` | f64 | 4 | `4x4,rhs=1` | - | 0.044 ± 0.000 | 0.033 ± 0.000 | 0.044 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 4 | `8x8,rhs=1` | - | 0.045 ± 0.001 | 0.035 ± 0.000 | 0.045 ± 0.000 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 4 | `16x16,rhs=1` | - | 0.079 ± 0.000 | 0.026 ± 0.000 | 0.218 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 4 | `2x2,rhs=1` | - | 0.074 ± 0.000 | 0.022 ± 0.000 | 0.211 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 4 | `32x32,rhs=1` | - | 0.088 ± 0.002 | 0.032 ± 0.000 | 0.230 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 4 | `4x4,rhs=1` | - | 0.074 ± 0.001 | 0.023 ± 0.000 | 0.211 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 4 | `8x8,rhs=1` | - | 0.077 ± 0.000 | 0.023 ± 0.000 | 0.212 ± 0.002 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 4 | `16x16,rhs=1` | - | 0.047 ± 0.001 | 0.026 ± 0.000 | 0.096 ± 0.001 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 4 | `2x2,rhs=1` | - | 0.044 ± 0.001 | 0.022 ± 0.000 | 0.091 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 4 | `32x32,rhs=1` | - | 0.052 ± 0.001 | 0.033 ± 0.000 | 0.108 ± 0.001 | 0.014 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 4 | `4x4,rhs=1` | - | 0.045 ± 0.001 | 0.022 ± 0.000 | 0.090 ± 0.000 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 4 | `8x8,rhs=1` | - | 0.045 ± 0.001 | 0.023 ± 0.000 | 0.091 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 4 | `16x16` | - | 0.071 ± 0.001 | 0.066 ± 0.000 | 0.071 ± 0.000 | 0.047 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 4 | `2x2` | - | 0.033 ± 0.000 | 0.015 ± 0.000 | 0.031 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 4 | `32x32` | - | 0.175 ± 0.001 | 0.209 ± 0.003 | 0.177 ± 0.001 | 0.136 ± 0.002 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 4 | `4x4` | - | 0.036 ± 0.000 | 0.019 ± 0.000 | 0.035 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 4 | `8x8` | - | 0.043 ± 0.001 | 0.029 ± 0.000 | 0.044 ± 0.000 | 0.015 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `16x16` | - | 0.148 ± 0.000 | 0.066 ± 0.000 | 0.169 ± 0.004 | 0.046 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `2x2` | - | 0.074 ± 0.001 | 0.016 ± 0.000 | 0.119 ± 0.002 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `32x32` | - | 0.361 ± 0.008 | 0.210 ± 0.001 | 0.293 ± 0.003 | 0.135 ± 0.001 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `4x4` | - | 0.079 ± 0.001 | 0.019 ± 0.000 | 0.123 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `8x8` | - | 0.094 ± 0.001 | 0.030 ± 0.000 | 0.135 ± 0.002 | 0.015 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `16x16` | - | 0.075 ± 0.001 | 0.065 ± 0.000 | 0.117 ± 0.001 | 0.046 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `2x2` | - | 0.038 ± 0.001 | 0.015 ± 0.000 | 0.075 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `32x32` | - | 0.186 ± 0.001 | 0.209 ± 0.002 | 0.226 ± 0.005 | 0.135 ± 0.001 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `4x4` | - | 0.041 ± 0.001 | 0.018 ± 0.000 | 0.078 ± 0.000 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `8x8` | - | 0.048 ± 0.001 | 0.029 ± 0.000 | 0.089 ± 0.001 | 0.015 ± 0.000 | - | - |
| small | `matmul` | f64 | 4 | `16x16` | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.002 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `matmul` | f64 | 4 | `2x2` | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `matmul` | f64 | 4 | `32x32` | - | 0.007 ± 0.000 | 0.007 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `matmul` | f64 | 4 | `4x4` | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `matmul` | f64 | 4 | `64x64` | - | 0.011 ± 0.000 | 0.012 ± 0.000 | 0.017 ± 0.000 | 0.022 ± 0.002 | - | - |
| small | `matmul` | f64 | 4 | `8x8` | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `qr` | f64 | 4 | `16x16` | - | 0.011 ± 0.000 | 0.010 ± 0.000 | 0.009 ± 0.000 | 0.013 ± 0.000 | - | - |
| small | `qr` | f64 | 4 | `2x2` | - | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `qr` | f64 | 4 | `32x32` | - | 0.026 ± 0.000 | 0.026 ± 0.000 | 0.021 ± 0.000 | 0.024 ± 0.003 | - | - |
| small | `qr` | f64 | 4 | `4x4` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.008 ± 0.000 | - | - |
| small | `qr` | f64 | 4 | `8x8` | - | 0.006 ± 0.000 | 0.005 ± 0.000 | 0.006 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `16x16,rhs=1` | - | 0.007 ± 0.000 | 0.008 ± 0.000 | 0.013 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `16x16,rhs=4` | - | 0.007 ± 0.000 | 0.008 ± 0.000 | 0.013 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `2x2,rhs=1` | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.011 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `2x2,rhs=4` | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.011 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `32x32,rhs=1` | - | 0.010 ± 0.000 | 0.011 ± 0.000 | 0.018 ± 0.000 | 0.010 ± 0.002 | - | - |
| small | `solve` | f64 | 4 | `32x32,rhs=4` | - | 0.010 ± 0.000 | 0.011 ± 0.000 | 0.020 ± 0.000 | 0.012 ± 0.003 | - | - |
| small | `solve` | f64 | 4 | `4x4,rhs=1` | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.011 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `4x4,rhs=4` | - | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.011 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `8x8,rhs=1` | - | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.011 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `8x8,rhs=4` | - | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.012 ± 0.000 | 0.008 ± 0.000 | - | - |
| small | `svd` | f64 | 4 | `16x16` | - | 0.041 ± 0.000 | 0.040 ± 0.000 | 0.043 ± 0.000 | 0.048 ± 0.000 | - | - |
| small | `svd` | f64 | 4 | `2x2` | - | 0.006 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.010 ± 0.000 | - | - |
| small | `svd` | f64 | 4 | `32x32` | - | 0.134 ± 0.000 | 0.134 ± 0.000 | 0.144 ± 0.000 | 0.134 ± 0.000 | - | - |
| small | `svd` | f64 | 4 | `4x4` | - | 0.008 ± 0.000 | 0.007 ± 0.000 | 0.009 ± 0.000 | 0.012 ± 0.000 | - | - |
| small | `svd` | f64 | 4 | `8x8` | - | 0.014 ± 0.000 | 0.013 ± 0.000 | 0.017 ± 0.000 | 0.019 ± 0.000 | - | - |

### Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`16x16xbatch1024 (native batch layout)`): `tenferro-eager` is 14.1x faster than the slowest successful cell (`jax-cpu`, 0.821 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`16x16xbatch1024 (native batch layout)`): `tenferro-trace` is 13.5x faster than the slowest successful cell (`jax-cpu`, 0.821 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`16x16xbatch16 (native batch layout)`): `tenferro-eager` is 13.5x faster than the slowest successful cell (`jax-cpu`, 0.101 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`16x16xbatch16 (native batch layout)`): `tenferro-trace` is 13.0x faster than the slowest successful cell (`jax-cpu`, 0.101 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`16x16xbatch64 (native batch layout)`): `tenferro-eager` is 10.5x faster than the slowest successful cell (`jax-cpu`, 0.106 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`16x16xbatch64 (native batch layout)`): `tenferro-trace` is 10.5x faster than the slowest successful cell (`jax-cpu`, 0.106 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch1024 (native batch layout)`): `tenferro-eager` is 21.9x faster than the slowest successful cell (`jax-cpu`, 0.100 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch1024 (native batch layout)`): `tenferro-trace` is 22.2x faster than the slowest successful cell (`jax-cpu`, 0.100 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch16 (native batch layout)`): `tenferro-eager` is 32.9x faster than the slowest successful cell (`jax-cpu`, 0.098 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch16 (native batch layout)`): `tenferro-trace` is 30.2x faster than the slowest successful cell (`jax-cpu`, 0.098 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch256 (native batch layout)`): `tenferro-eager` is 28.7x faster than the slowest successful cell (`jax-cpu`, 0.100 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch256 (native batch layout)`): `tenferro-trace` is 27.2x faster than the slowest successful cell (`jax-cpu`, 0.100 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch64 (native batch layout)`): `tenferro-eager` is 31.2x faster than the slowest successful cell (`jax-cpu`, 0.100 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch64 (native batch layout)`): `tenferro-trace` is 28.7x faster than the slowest successful cell (`jax-cpu`, 0.100 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch1024 (native batch layout)`): `tenferro-eager` is 15.6x faster than the slowest successful cell (`jax-cpu`, 0.180 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch1024 (native batch layout)`): `tenferro-trace` is 15.5x faster than the slowest successful cell (`jax-cpu`, 0.180 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch16 (native batch layout)`): `tenferro-eager` is 28.9x faster than the slowest successful cell (`jax-cpu`, 0.100 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch16 (native batch layout)`): `tenferro-trace` is 27.2x faster than the slowest successful cell (`jax-cpu`, 0.100 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch256 (native batch layout)`): `tenferro-eager` is 12.7x faster than the slowest successful cell (`jax-cpu`, 0.102 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch256 (native batch layout)`): `tenferro-trace` is 12.6x faster than the slowest successful cell (`jax-cpu`, 0.102 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch64 (native batch layout)`): `tenferro-eager` is 22.9x faster than the slowest successful cell (`jax-cpu`, 0.100 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch64 (native batch layout)`): `tenferro-trace` is 21.5x faster than the slowest successful cell (`jax-cpu`, 0.100 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`8x8xbatch16 (native batch layout)`): `tenferro-eager` is 21.2x faster than the slowest successful cell (`jax-cpu`, 0.100 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`8x8xbatch16 (native batch layout)`): `tenferro-trace` is 19.9x faster than the slowest successful cell (`jax-cpu`, 0.100 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`8x8xbatch64 (native batch layout)`): `tenferro-eager` is 11.8x faster than the slowest successful cell (`jax-cpu`, 0.100 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`8x8xbatch64 (native batch layout)`): `tenferro-trace` is 11.5x faster than the slowest successful cell (`jax-cpu`, 0.100 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=4, shape=`16x16xbatch1024 (native batch layout)`): `tenferro-eager` is 21.0x faster than the slowest successful cell (`pytorch-cpu`, 6.521 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=4, shape=`16x16xbatch1024 (native batch layout)`): `tenferro-trace` is 28.3x faster than the slowest successful cell (`pytorch-cpu`, 6.521 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=4, shape=`16x16xbatch256 (native batch layout)`): `tenferro-eager` is 14.4x faster than the slowest successful cell (`pytorch-cpu`, 1.668 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=4, shape=`16x16xbatch256 (native batch layout)`): `tenferro-trace` is 22.2x faster than the slowest successful cell (`pytorch-cpu`, 1.668 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=4, shape=`16x16xbatch64 (native batch layout)`): `tenferro-trace` is 12.6x faster than the slowest successful cell (`pytorch-cpu`, 0.453 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=4, shape=`4x4xbatch1024 (native batch layout)`): `tenferro-trace` is 12.9x faster than the slowest successful cell (`jax-cpu`, 0.526 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=4, shape=`8x8xbatch1024 (native batch layout)`): `tenferro-eager` is 28.9x faster than the slowest successful cell (`pytorch-cpu`, 4.685 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=4, shape=`8x8xbatch1024 (native batch layout)`): `tenferro-trace` is 40.5x faster than the slowest successful cell (`pytorch-cpu`, 4.685 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=4, shape=`8x8xbatch256 (native batch layout)`): `tenferro-eager` is 16.1x faster than the slowest successful cell (`pytorch-cpu`, 1.264 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=4, shape=`8x8xbatch256 (native batch layout)`): `tenferro-trace` is 26.9x faster than the slowest successful cell (`pytorch-cpu`, 1.264 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=4, shape=`8x8xbatch64 (native batch layout)`): `tenferro-trace` is 12.9x faster than the slowest successful cell (`pytorch-cpu`, 0.357 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`16x16`): `tenferro-eager` is 28.8x faster than the slowest successful cell (`jax-cpu`, 0.099 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`16x16`): `tenferro-trace` is 15.3x faster than the slowest successful cell (`jax-cpu`, 0.099 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`2x2`): `pytorch-cpu` is 10.2x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`2x2`): `tenferro-eager` is 31.7x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`2x2`): `tenferro-trace` is 16.1x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`32x32`): `tenferro-eager` is 13.5x faster than the slowest successful cell (`jax-cpu`, 0.100 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`4x4`): `pytorch-cpu` is 10.2x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`4x4`): `tenferro-eager` is 31.1x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`4x4`): `tenferro-trace` is 15.6x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`8x8`): `pytorch-cpu` is 10.2x faster than the slowest successful cell (`jax-cpu`, 0.099 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`8x8`): `tenferro-eager` is 29.6x faster than the slowest successful cell (`jax-cpu`, 0.099 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`8x8`): `tenferro-trace` is 15.5x faster than the slowest successful cell (`jax-cpu`, 0.099 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_eigh_jvp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 11.5x faster than the slowest successful cell (`tenferro-eager`, 0.092 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`16x16`): `jax-cpu` is 17.6x faster than the slowest successful cell (`tenferro-eager`, 0.249 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 24.7x faster than the slowest successful cell (`tenferro-eager`, 0.235 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`32x32`): `jax-cpu` is 13.5x faster than the slowest successful cell (`tenferro-eager`, 0.316 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 23.2x faster than the slowest successful cell (`tenferro-eager`, 0.237 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`8x8`): `jax-cpu` is 16.2x faster than the slowest successful cell (`tenferro-eager`, 0.242 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 11.5x faster than the slowest successful cell (`pytorch-cpu`, 0.106 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 10.3x faster than the slowest successful cell (`pytorch-cpu`, 0.107 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=4, shape=`16x16`): `jax-cpu` is 21.5x faster than the slowest successful cell (`tenferro-eager`, 0.280 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 28.5x faster than the slowest successful cell (`tenferro-eager`, 0.259 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=4, shape=`32x32`): `jax-cpu` is 10.8x faster than the slowest successful cell (`tenferro-eager`, 0.376 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 24.7x faster than the slowest successful cell (`tenferro-eager`, 0.260 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=4, shape=`8x8`): `jax-cpu` is 19.2x faster than the slowest successful cell (`tenferro-eager`, 0.265 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 11.4x faster than the slowest successful cell (`pytorch-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`16x16,rhs=1`): `jax-cpu` is 18.0x faster than the slowest successful cell (`pytorch-cpu`, 0.218 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`2x2,rhs=1`): `jax-cpu` is 23.3x faster than the slowest successful cell (`pytorch-cpu`, 0.211 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`32x32,rhs=1`): `jax-cpu` is 18.4x faster than the slowest successful cell (`pytorch-cpu`, 0.230 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`4x4,rhs=1`): `jax-cpu` is 22.7x faster than the slowest successful cell (`pytorch-cpu`, 0.211 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`8x8,rhs=1`): `jax-cpu` is 21.3x faster than the slowest successful cell (`pytorch-cpu`, 0.212 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_jvp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 13.1x faster than the slowest successful cell (`pytorch-cpu`, 0.119 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_jvp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 10.4x faster than the slowest successful cell (`pytorch-cpu`, 0.123 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

### Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

No cell exceeded the conservative physical bound by more than 10x.

## Threads: 8

Source report: `data/results/evo2-zen5-16c/cpu/einsum/20261212_133536/cpu_ops_report.md`.


- Suite: `cpu/cpu_ops`
- Target profile: `evo2-zen5-16c`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/evo2-zen5-16c/cpu/einsum/20261212_133536/run.yaml`
- Timestamp: `2026-12-12T04:35:36.239209+00:00`

Latest run: `./scripts/run_all.sh 8`.

This file is generated from one CPU ops run under `data/results/evo2-zen5-16c/cpu/einsum/20261212_133536`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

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
  - linked BLAS/LAPACK libs: `/home/shinaoka/work/tenferro-evo2-0.12/tenferro-benchmark/.venv/lib/python3.12/site-packages/torch/lib/libgomp.so.1`
- JAX: dot backend `xla_cpu`, version `0.10.1`, jaxlib `0.10.1`, default backend `cpu`, LAPACK provider `none_detected`


- CSV: `data/results/evo2-zen5-16c/cpu/einsum/20261212_133536/cpu_ops_t8_20261212_133536.csv`

### CPU Benchmark Items

Small rows use time/memory-bounded batches, normalized per operation. Tenferro eager/trace share a CPU execution scope outside timing. Eager primal and backward rows reuse a borrowed session entered before sampling. A backward row times the forward pass plus `EagerTensor::backward` run through that session's engine, one operation per sample; its gradients are checked against scalar references before timing, and accumulated gradients are cleared after every sample, outside timing. Raw JSONL records contain batch durations and operation counts.

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| batched | `batched_eigh` | f64 | 8 | `16x16xbatch1024 (native batch layout)` | - | 2.755 ± 0.001 | 2.770 ± 0.007 | 18.085 ± 0.038 | 5.166 ± 2.075 | - | - |
| batched | `batched_eigh` | f64 | 8 | `16x16xbatch16 (native batch layout)` | - | 0.050 ± 0.000 | 0.049 ± 0.000 | 0.273 ± 0.000 | 0.246 ± 0.002 | - | - |
| batched | `batched_eigh` | f64 | 8 | `16x16xbatch256 (native batch layout)` | - | 0.690 ± 0.002 | 0.691 ± 0.002 | 4.559 ± 0.007 | 1.653 ± 0.110 | - | - |
| batched | `batched_eigh` | f64 | 8 | `16x16xbatch64 (native batch layout)` | - | 0.179 ± 0.000 | 0.175 ± 0.000 | 1.118 ± 0.002 | 0.408 ± 0.015 | - | - |
| batched | `batched_eigh` | f64 | 8 | `2x2xbatch1024 (native batch layout)` | - | 0.384 ± 0.000 | 0.384 ± 0.000 | 0.335 ± 0.013 | 0.272 ± 0.001 | - | - |
| batched | `batched_eigh` | f64 | 8 | `2x2xbatch16 (native batch layout)` | - | 0.010 ± 0.000 | 0.010 ± 0.000 | 0.011 ± 0.000 | 0.011 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 8 | `2x2xbatch256 (native batch layout)` | - | 0.100 ± 0.000 | 0.099 ± 0.000 | 0.088 ± 0.000 | 0.073 ± 0.001 | - | - |
| batched | `batched_eigh` | f64 | 8 | `2x2xbatch64 (native batch layout)` | - | 0.029 ± 0.000 | 0.028 ± 0.000 | 0.026 ± 0.000 | 0.021 ± 0.001 | - | - |
| batched | `batched_eigh` | f64 | 8 | `4x4xbatch1024 (native batch layout)` | - | 0.254 ± 0.001 | 0.253 ± 0.000 | 1.732 ± 0.001 | 1.143 ± 0.007 | - | - |
| batched | `batched_eigh` | f64 | 8 | `4x4xbatch16 (native batch layout)` | - | 0.034 ± 0.000 | 0.033 ± 0.000 | 0.033 ± 0.000 | 0.034 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 8 | `4x4xbatch256 (native batch layout)` | - | 0.492 ± 0.001 | 0.489 ± 0.001 | 0.438 ± 0.000 | 0.435 ± 0.001 | - | - |
| batched | `batched_eigh` | f64 | 8 | `4x4xbatch64 (native batch layout)` | - | 0.126 ± 0.000 | 0.125 ± 0.000 | 0.113 ± 0.000 | 0.112 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 8 | `8x8xbatch1024 (native batch layout)` | - | 0.758 ± 0.001 | 0.760 ± 0.002 | 5.244 ± 0.004 | 2.295 ± 0.098 | - | - |
| batched | `batched_eigh` | f64 | 8 | `8x8xbatch16 (native batch layout)` | - | 0.095 ± 0.000 | 0.094 ± 0.000 | 0.087 ± 0.000 | 0.097 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 8 | `8x8xbatch256 (native batch layout)` | - | 0.196 ± 0.000 | 0.195 ± 0.000 | 1.315 ± 0.001 | 0.557 ± 0.012 | - | - |
| batched | `batched_eigh` | f64 | 8 | `8x8xbatch64 (native batch layout)` | - | 0.055 ± 0.000 | 0.054 ± 0.000 | 0.333 ± 0.000 | 0.374 ± 0.000 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `16x16xbatch1024 (native batch layout)` | - | 0.031 ± 0.000 | 0.033 ± 0.000 | 0.124 ± 0.007 | 0.814 ± 0.009 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `16x16xbatch16 (native batch layout)` | - | 0.007 ± 0.000 | 0.008 ± 0.000 | 0.013 ± 0.000 | 0.100 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `16x16xbatch256 (native batch layout)` | - | 0.014 ± 0.000 | 0.013 ± 0.000 | 0.035 ± 0.000 | 0.170 ± 0.002 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `16x16xbatch64 (native batch layout)` | - | 0.009 ± 0.000 | 0.009 ± 0.000 | 0.018 ± 0.000 | 0.105 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `2x2xbatch1024 (native batch layout)` | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.029 ± 0.000 | 0.100 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `2x2xbatch16 (native batch layout)` | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.010 ± 0.000 | 0.097 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `2x2xbatch256 (native batch layout)` | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.014 ± 0.000 | 0.099 ± 0.000 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `2x2xbatch64 (native batch layout)` | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.011 ± 0.000 | 0.099 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `4x4xbatch1024 (native batch layout)` | - | 0.010 ± 0.000 | 0.010 ± 0.000 | 0.043 ± 0.000 | 0.183 ± 0.000 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `4x4xbatch16 (native batch layout)` | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.011 ± 0.000 | 0.099 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `4x4xbatch256 (native batch layout)` | - | 0.008 ± 0.000 | 0.008 ± 0.000 | 0.034 ± 0.000 | 0.100 ± 0.000 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `4x4xbatch64 (native batch layout)` | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.016 ± 0.000 | 0.099 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `8x8xbatch1024 (native batch layout)` | - | 0.021 ± 0.000 | 0.021 ± 0.000 | 0.034 ± 0.000 | 0.292 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `8x8xbatch16 (native batch layout)` | - | 0.005 ± 0.000 | 0.005 ± 0.000 | 0.011 ± 0.000 | 0.100 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `8x8xbatch256 (native batch layout)` | - | 0.011 ± 0.000 | 0.011 ± 0.000 | 0.018 ± 0.000 | 0.107 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `8x8xbatch64 (native batch layout)` | - | 0.008 ± 0.000 | 0.009 ± 0.000 | 0.013 ± 0.000 | 0.100 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 8 | `16x16xbatch1024 (native batch layout)` | - | 0.812 ± 0.003 | 0.823 ± 0.002 | 3.656 ± 0.023 | 1.283 ± 0.345 | - | - |
| batched | `batched_qr` | f64 | 8 | `16x16xbatch16 (native batch layout)` | - | 0.021 ± 0.000 | 0.020 ± 0.000 | 0.064 ± 0.000 | 0.091 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 8 | `16x16xbatch256 (native batch layout)` | - | 0.212 ± 0.000 | 0.214 ± 0.001 | 0.928 ± 0.004 | 0.358 ± 0.028 | - | - |
| batched | `batched_qr` | f64 | 8 | `16x16xbatch64 (native batch layout)` | - | 0.060 ± 0.000 | 0.057 ± 0.000 | 0.241 ± 0.001 | 0.243 ± 0.004 | - | - |
| batched | `batched_qr` | f64 | 8 | `2x2xbatch1024 (native batch layout)` | - | 0.217 ± 0.000 | 0.217 ± 0.000 | 0.136 ± 0.000 | 0.220 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 8 | `2x2xbatch16 (native batch layout)` | - | 0.008 ± 0.000 | 0.007 ± 0.000 | 0.007 ± 0.000 | 0.010 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 8 | `2x2xbatch256 (native batch layout)` | - | 0.058 ± 0.000 | 0.057 ± 0.000 | 0.038 ± 0.000 | 0.058 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 8 | `2x2xbatch64 (native batch layout)` | - | 0.018 ± 0.000 | 0.017 ± 0.000 | 0.013 ± 0.000 | 0.021 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 8 | `4x4xbatch1024 (native batch layout)` | - | 0.078 ± 0.000 | 0.078 ± 0.000 | 0.413 ± 0.000 | 0.640 ± 0.001 | - | - |
| batched | `batched_qr` | f64 | 8 | `4x4xbatch16 (native batch layout)` | - | 0.013 ± 0.000 | 0.012 ± 0.000 | 0.012 ± 0.000 | 0.017 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 8 | `4x4xbatch256 (native batch layout)` | - | 0.140 ± 0.000 | 0.139 ± 0.000 | 0.108 ± 0.001 | 0.163 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 8 | `4x4xbatch64 (native batch layout)` | - | 0.039 ± 0.000 | 0.038 ± 0.000 | 0.031 ± 0.000 | 0.044 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 8 | `8x8xbatch1024 (native batch layout)` | - | 0.233 ± 0.001 | 0.229 ± 0.000 | 1.080 ± 0.003 | 0.647 ± 0.026 | - | - |
| batched | `batched_qr` | f64 | 8 | `8x8xbatch16 (native batch layout)` | - | 0.031 ± 0.000 | 0.030 ± 0.000 | 0.022 ± 0.000 | 0.032 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 8 | `8x8xbatch256 (native batch layout)` | - | 0.064 ± 0.000 | 0.062 ± 0.000 | 0.279 ± 0.000 | 0.456 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 8 | `8x8xbatch64 (native batch layout)` | - | 0.111 ± 0.000 | 0.110 ± 0.000 | 0.073 ± 0.000 | 0.117 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 8 | `16x16xbatch1024 (native batch layout),rhs=1` | - | 0.225 ± 0.001 | 0.292 ± 0.002 | 0.476 ± 0.002 | 1.148 ± 0.085 | - | - |
| batched | `batched_solve` | f64 | 8 | `16x16xbatch16 (native batch layout),rhs=1` | - | 0.032 ± 0.000 | 0.032 ± 0.000 | 0.023 ± 0.000 | 0.040 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 8 | `16x16xbatch256 (native batch layout),rhs=1` | - | 0.064 ± 0.000 | 0.082 ± 0.000 | 0.142 ± 0.000 | 0.334 ± 0.014 | - | - |
| batched | `batched_solve` | f64 | 8 | `16x16xbatch64 (native batch layout),rhs=1` | - | 0.024 ± 0.000 | 0.032 ± 0.000 | 0.049 ± 0.000 | 0.132 ± 0.004 | - | - |
| batched | `batched_solve` | f64 | 8 | `2x2xbatch1024 (native batch layout),rhs=1` | - | 0.150 ± 0.000 | 0.116 ± 0.000 | 0.054 ± 0.000 | 0.230 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 8 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.008 ± 0.000 | 0.008 ± 0.000 | 0.014 ± 0.000 | 0.010 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 8 | `2x2xbatch256 (native batch layout),rhs=1` | - | 0.042 ± 0.000 | 0.035 ± 0.000 | 0.024 ± 0.000 | 0.062 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 8 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.015 ± 0.000 | 0.014 ± 0.000 | 0.016 ± 0.000 | 0.019 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 8 | `4x4xbatch1024 (native batch layout),rhs=1` | - | 0.038 ± 0.000 | 0.056 ± 0.000 | 0.075 ± 0.000 | 0.327 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 8 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.009 ± 0.000 | 0.010 ± 0.000 | 0.015 ± 0.000 | 0.013 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 8 | `4x4xbatch256 (native batch layout),rhs=1` | - | 0.059 ± 0.001 | 0.053 ± 0.000 | 0.029 ± 0.000 | 0.087 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 8 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.019 ± 0.000 | 0.018 ± 0.000 | 0.018 ± 0.000 | 0.026 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 8 | `8x8xbatch1024 (native batch layout),rhs=1` | - | 0.087 ± 0.000 | 0.118 ± 0.001 | 0.206 ± 0.000 | 0.633 ± 0.007 | - | - |
| batched | `batched_solve` | f64 | 8 | `8x8xbatch16 (native batch layout),rhs=1` | - | 0.015 ± 0.000 | 0.015 ± 0.000 | 0.018 ± 0.000 | 0.014 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 8 | `8x8xbatch256 (native batch layout),rhs=1` | - | 0.029 ± 0.001 | 0.037 ± 0.000 | 0.067 ± 0.000 | 0.171 ± 0.002 | - | - |
| batched | `batched_solve` | f64 | 8 | `8x8xbatch64 (native batch layout),rhs=1` | - | 0.043 ± 0.000 | 0.040 ± 0.000 | 0.027 ± 0.000 | 0.049 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 8 | `16x16xbatch1024 (native batch layout)` | - | 4.756 ± 0.007 | 4.767 ± 0.006 | 39.784 ± 0.154 | 5.366 ± 0.778 | - | - |
| batched | `batched_svd` | f64 | 8 | `16x16xbatch16 (native batch layout)` | - | 0.082 ± 0.000 | 0.081 ± 0.000 | 0.612 ± 0.000 | 0.297 ± 0.060 | - | - |
| batched | `batched_svd` | f64 | 8 | `16x16xbatch256 (native batch layout)` | - | 1.199 ± 0.001 | 1.202 ± 0.001 | 10.017 ± 0.006 | 2.468 ± 0.321 | - | - |
| batched | `batched_svd` | f64 | 8 | `16x16xbatch64 (native batch layout)` | - | 0.307 ± 0.000 | 0.304 ± 0.000 | 2.491 ± 0.007 | 0.688 ± 0.027 | - | - |
| batched | `batched_svd` | f64 | 8 | `2x2xbatch1024 (native batch layout)` | - | 0.885 ± 0.004 | 0.881 ± 0.003 | 0.873 ± 0.002 | 1.042 ± 0.002 | - | - |
| batched | `batched_svd` | f64 | 8 | `2x2xbatch16 (native batch layout)` | - | 0.019 ± 0.000 | 0.018 ± 0.000 | 0.020 ± 0.000 | 0.025 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 8 | `2x2xbatch256 (native batch layout)` | - | 0.225 ± 0.001 | 0.224 ± 0.000 | 0.223 ± 0.000 | 0.259 ± 0.003 | - | - |
| batched | `batched_svd` | f64 | 8 | `2x2xbatch64 (native batch layout)` | - | 0.061 ± 0.000 | 0.059 ± 0.000 | 0.061 ± 0.000 | 0.074 ± 0.001 | - | - |
| batched | `batched_svd` | f64 | 8 | `4x4xbatch1024 (native batch layout)` | - | 0.404 ± 0.001 | 0.401 ± 0.001 | 3.560 ± 0.007 | 1.104 ± 0.005 | - | - |
| batched | `batched_svd` | f64 | 8 | `4x4xbatch16 (native batch layout)` | - | 0.052 ± 0.000 | 0.051 ± 0.000 | 0.061 ± 0.000 | 0.061 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 8 | `4x4xbatch256 (native batch layout)` | - | 0.779 ± 0.001 | 0.775 ± 0.001 | 0.894 ± 0.001 | 0.842 ± 0.003 | - | - |
| batched | `batched_svd` | f64 | 8 | `4x4xbatch64 (native batch layout)` | - | 0.199 ± 0.000 | 0.198 ± 0.000 | 0.227 ± 0.000 | 0.214 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 8 | `8x8xbatch1024 (native batch layout)` | - | 1.269 ± 0.002 | 1.274 ± 0.002 | 12.193 ± 0.035 | 2.795 ± 0.663 | - | - |
| batched | `batched_svd` | f64 | 8 | `8x8xbatch16 (native batch layout)` | - | 0.160 ± 0.000 | 0.158 ± 0.000 | 0.195 ± 0.000 | 0.172 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 8 | `8x8xbatch256 (native batch layout)` | - | 0.324 ± 0.000 | 0.324 ± 0.001 | 3.054 ± 0.002 | 0.566 ± 0.055 | - | - |
| batched | `batched_svd` | f64 | 8 | `8x8xbatch64 (native batch layout)` | - | 0.088 ± 0.000 | 0.087 ± 0.000 | 0.766 ± 0.001 | 0.463 ± 0.007 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `16x16xbatch1024 (native batch layout)` | - | 0.226 ± 0.003 | 0.127 ± 0.001 | 6.536 ± 0.065 | 1.969 ± 0.044 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `16x16xbatch16 (native batch layout)` | - | 0.049 ± 0.001 | 0.025 ± 0.000 | 0.169 ± 0.001 | 0.034 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `16x16xbatch256 (native batch layout)` | - | 0.104 ± 0.002 | 0.055 ± 0.000 | 1.683 ± 0.016 | 0.497 ± 0.006 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `16x16xbatch64 (native batch layout)` | - | 0.063 ± 0.001 | 0.031 ± 0.000 | 0.452 ± 0.002 | 0.123 ± 0.006 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `2x2xbatch1024 (native batch layout)` | - | 0.038 ± 0.001 | 0.017 ± 0.000 | 0.127 ± 0.000 | 0.016 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `2x2xbatch16 (native batch layout)` | - | 0.030 ± 0.001 | 0.010 ± 0.000 | 0.069 ± 0.000 | 0.008 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `2x2xbatch256 (native batch layout)` | - | 0.033 ± 0.000 | 0.012 ± 0.000 | 0.084 ± 0.000 | 0.014 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `2x2xbatch64 (native batch layout)` | - | 0.031 ± 0.001 | 0.011 ± 0.000 | 0.071 ± 0.000 | 0.010 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `4x4xbatch1024 (native batch layout)` | - | 0.064 ± 0.001 | 0.033 ± 0.000 | 0.173 ± 0.001 | 0.530 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `4x4xbatch16 (native batch layout)` | - | 0.032 ± 0.000 | 0.012 ± 0.000 | 0.072 ± 0.000 | 0.014 ± 0.004 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `4x4xbatch256 (native batch layout)` | - | 0.048 ± 0.000 | 0.027 ± 0.000 | 0.143 ± 0.000 | 0.136 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `4x4xbatch64 (native batch layout)` | - | 0.035 ± 0.001 | 0.015 ± 0.000 | 0.088 ± 0.000 | 0.038 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `8x8xbatch1024 (native batch layout)` | - | 0.128 ± 0.001 | 0.077 ± 0.001 | 4.837 ± 0.014 | 0.862 ± 0.024 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `8x8xbatch16 (native batch layout)` | - | 0.037 ± 0.001 | 0.016 ± 0.000 | 0.144 ± 0.000 | 0.017 ± 0.003 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `8x8xbatch256 (native batch layout)` | - | 0.067 ± 0.001 | 0.037 ± 0.000 | 1.274 ± 0.003 | 0.211 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `8x8xbatch64 (native batch layout)` | - | 0.052 ± 0.001 | 0.028 ± 0.001 | 0.360 ± 0.001 | 0.057 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `16x16xbatch1024 (native batch layout),rhs=1` | - | 0.524 ± 0.004 | 1.175 ± 0.005 | 0.938 ± 0.007 | 2.440 ± 0.035 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `16x16xbatch16 (native batch layout),rhs=1` | - | 0.085 ± 0.002 | 0.127 ± 0.000 | 0.081 ± 0.000 | 0.064 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `16x16xbatch256 (native batch layout),rhs=1` | - | 0.189 ± 0.002 | 0.352 ± 0.001 | 0.348 ± 0.001 | 0.666 ± 0.011 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `16x16xbatch64 (native batch layout),rhs=1` | - | 0.128 ± 0.004 | 0.194 ± 0.000 | 0.166 ± 0.001 | 0.217 ± 0.004 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `2x2xbatch1024 (native batch layout),rhs=1` | - | 0.293 ± 0.003 | 0.542 ± 0.006 | 0.134 ± 0.000 | 0.470 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.050 ± 0.001 | 0.042 ± 0.000 | 0.052 ± 0.000 | 0.019 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `2x2xbatch256 (native batch layout),rhs=1` | - | 0.108 ± 0.002 | 0.160 ± 0.000 | 0.072 ± 0.000 | 0.124 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.062 ± 0.001 | 0.066 ± 0.000 | 0.056 ± 0.000 | 0.037 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `4x4xbatch1024 (native batch layout),rhs=1` | - | 0.256 ± 0.002 | 0.395 ± 0.001 | 0.211 ± 0.001 | 0.663 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.051 ± 0.001 | 0.046 ± 0.000 | 0.053 ± 0.000 | 0.016 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `4x4xbatch256 (native batch layout),rhs=1` | - | 0.131 ± 0.002 | 0.223 ± 0.001 | 0.091 ± 0.000 | 0.173 ± 0.002 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.068 ± 0.001 | 0.081 ± 0.000 | 0.061 ± 0.000 | 0.050 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `8x8xbatch1024 (native batch layout),rhs=1` | - | 0.236 ± 0.001 | 0.472 ± 0.005 | 0.536 ± 0.002 | 1.181 ± 0.020 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `8x8xbatch16 (native batch layout),rhs=1` | - | 0.060 ± 0.001 | 0.066 ± 0.000 | 0.062 ± 0.000 | 0.027 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `8x8xbatch256 (native batch layout),rhs=1` | - | 0.163 ± 0.002 | 0.254 ± 0.000 | 0.218 ± 0.001 | 0.308 ± 0.002 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `8x8xbatch64 (native batch layout),rhs=1` | - | 0.100 ± 0.001 | 0.162 ± 0.000 | 0.092 ± 0.001 | 0.087 ± 0.001 | - | - |
| large | `eigh` | f64 | 8 | `1024x1024` | - | 41.469 ± 0.035 | 41.623 ± 0.115 | 82.679 ± 39.230 | 161.755 ± 32.794 | - | - |
| large | `eigh` | f64 | 8 | `128x128` | - | 1.238 ± 0.002 | 1.245 ± 0.002 | 0.971 ± 0.043 | 1.259 ± 0.007 | - | - |
| large | `eigh` | f64 | 8 | `256x256` | - | 5.238 ± 0.013 | 5.263 ± 0.014 | 3.655 ± 0.185 | 5.300 ± 0.018 | - | - |
| large | `eigh` | f64 | 8 | `512x512` | - | 10.563 ± 0.010 | 10.121 ± 0.021 | 12.899 ± 0.154 | 25.257 ± 1.602 | - | - |
| large | `eigh` | f64 | 8 | `64x64` | - | 0.274 ± 0.001 | 0.271 ± 0.000 | 0.188 ± 0.000 | 0.295 ± 0.000 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 8 | `1024x1024` | - | 102.212 ± 0.337 | 93.640 ± 0.378 | 89.991 ± 1.803 | 107.841 ± 5.115 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 8 | `256x256` | - | 10.929 ± 0.013 | 8.970 ± 0.092 | 3.171 ± 0.060 | 5.651 ± 0.135 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 8 | `512x512` | - | 21.782 ± 0.022 | 22.846 ± 0.015 | 14.144 ± 0.847 | 25.526 ± 2.061 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 8 | `1024x1024` | - | 57.687 ± 3.675 | 92.822 ± 0.415 | 64.096 ± 0.387 | 109.093 ± 4.762 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 8 | `256x256` | - | 5.616 ± 0.026 | 9.012 ± 0.065 | 2.865 ± 0.014 | 5.754 ± 0.378 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 8 | `512x512` | - | 11.462 ± 0.089 | 22.824 ± 0.041 | 11.058 ± 0.041 | 26.297 ± 1.764 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 8 | `1024x1024` | - | 52.361 ± 2.426 | 29.094 ± 0.055 | 112.915 ± 0.844 | 43.060 ± 3.720 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 8 | `256x256` | - | 2.224 ± 0.008 | 1.437 ± 0.003 | 2.493 ± 0.024 | 1.293 ± 0.090 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 8 | `512x512` | - | 9.116 ± 0.142 | 5.670 ± 0.008 | 19.258 ± 0.244 | 6.760 ± 0.616 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 8 | `1024x1024` | - | 51.222 ± 0.755 | 32.533 ± 0.086 | 51.855 ± 0.667 | 41.056 ± 2.692 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 8 | `256x256` | - | 1.787 ± 0.002 | 1.499 ± 0.007 | 1.269 ± 0.010 | 1.430 ± 0.048 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 8 | `512x512` | - | 8.145 ± 0.069 | 6.231 ± 0.022 | 8.025 ± 0.022 | 7.388 ± 0.184 | - | - |
| large | `grad_sum_matmul` | f64 | 8 | `1024x1024` | - | 3.212 ± 0.010 | 3.196 ± 0.009 | 10.117 ± 0.026 | 7.730 ± 0.494 | - | - |
| large | `grad_sum_matmul` | f64 | 8 | `128x128` | - | 0.029 ± 0.000 | 0.025 ± 0.000 | 0.033 ± 0.000 | 0.098 ± 0.009 | - | - |
| large | `grad_sum_matmul` | f64 | 8 | `256x256` | - | 0.088 ± 0.001 | 0.083 ± 0.001 | 0.150 ± 0.001 | 0.309 ± 0.040 | - | - |
| large | `grad_sum_matmul` | f64 | 8 | `512x512` | - | 0.445 ± 0.008 | 0.441 ± 0.006 | 1.709 ± 0.008 | 1.303 ± 0.075 | - | - |
| large | `grad_sum_matmul` | f64 | 8 | `64x64` | - | 0.016 ± 0.001 | 0.012 ± 0.000 | 0.013 ± 0.008 | 0.032 ± 0.012 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 8 | `1024x1024` | - | 13.355 ± 0.244 | 11.142 ± 0.045 | 26.880 ± 0.036 | 21.399 ± 0.756 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 8 | `128x128` | - | 0.107 ± 0.001 | 0.074 ± 0.000 | 0.121 ± 0.001 | 0.209 ± 0.017 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 8 | `256x256` | - | 0.303 ± 0.004 | 0.247 ± 0.001 | 0.480 ± 0.002 | 0.657 ± 0.050 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 8 | `512x512` | - | 1.668 ± 0.061 | 1.620 ± 0.152 | 4.426 ± 0.028 | 3.364 ± 0.355 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 8 | `64x64` | - | 0.057 ± 0.001 | 0.037 ± 0.000 | 0.054 ± 0.000 | 0.052 ± 0.001 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 8 | `1024x1024` | - | 78.458 ± 0.687 | 48.273 ± 0.361 | 77.930 ± 0.710 | 84.457 ± 5.294 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 8 | `256x256` | - | 2.929 ± 0.011 | 2.094 ± 0.007 | 2.179 ± 0.010 | 2.986 ± 0.364 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 8 | `512x512` | - | 13.543 ± 0.050 | 9.372 ± 0.067 | 13.195 ± 0.094 | 16.503 ± 1.843 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 8 | `1024x1024` | - | 66.437 ± 0.507 | 46.939 ± 0.251 | 78.662 ± 1.002 | 86.833 ± 6.753 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 8 | `256x256` | - | 2.020 ± 0.008 | 2.106 ± 0.005 | 2.299 ± 0.014 | 3.304 ± 0.308 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 8 | `512x512` | - | 10.519 ± 0.032 | 9.062 ± 0.130 | 14.518 ± 0.105 | 17.483 ± 0.801 | - | - |
| large | `grad_sum_solve_backward` | f64 | 8 | `1024x1024,rhs=1` | - | 3.703 ± 0.076 | 10.253 ± 0.043 | 6.666 ± 0.078 | 8.326 ± 2.720 | - | - |
| large | `grad_sum_solve_backward` | f64 | 8 | `128x128,rhs=1` | - | 0.141 ± 0.001 | 0.263 ± 0.001 | 0.169 ± 0.001 | 0.127 ± 0.001 | - | - |
| large | `grad_sum_solve_backward` | f64 | 8 | `256x256,rhs=1` | - | 0.323 ± 0.003 | 0.754 ± 0.001 | 0.566 ± 0.005 | 0.776 ± 0.187 | - | - |
| large | `grad_sum_solve_backward` | f64 | 8 | `512x512,rhs=1` | - | 0.890 ± 0.006 | 2.491 ± 0.018 | 1.811 ± 0.018 | 2.466 ± 0.198 | - | - |
| large | `grad_sum_solve_backward` | f64 | 8 | `64x64,rhs=1` | - | 0.075 ± 0.001 | 0.099 ± 0.001 | 0.073 ± 0.000 | 0.043 ± 0.002 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 8 | `1024x1024,rhs=1` | - | 8.111 ± 0.028 | 7.024 ± 0.027 | 5.524 ± 1.215 | 6.490 ± 0.220 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 8 | `256x256,rhs=1` | - | 0.569 ± 0.005 | 0.477 ± 0.003 | 0.531 ± 0.018 | 0.586 ± 0.033 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 8 | `512x512,rhs=1` | - | 1.700 ± 0.014 | 1.622 ± 0.010 | 1.341 ± 0.031 | 2.197 ± 0.111 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 8 | `1024x1024,rhs=1` | - | 3.944 ± 0.077 | 6.656 ± 0.018 | 10.326 ± 0.101 | 6.637 ± 0.984 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 8 | `256x256,rhs=1` | - | 0.325 ± 0.003 | 0.482 ± 0.003 | 0.596 ± 0.015 | 0.578 ± 0.079 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 8 | `512x512,rhs=1` | - | 0.924 ± 0.014 | 1.651 ± 0.006 | 1.948 ± 0.019 | 2.026 ± 0.020 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 8 | `1024x1024` | - | 122.678 ± 0.500 | 195.290 ± 0.498 | 219.019 ± 5.485 | 329.824 ± 9.147 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 8 | `128x128` | - | 1.945 ± 0.004 | 2.866 ± 0.008 | 2.033 ± 0.006 | 2.813 ± 0.970 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 8 | `256x256` | - | 9.472 ± 0.030 | 14.724 ± 0.042 | 9.349 ± 0.019 | 10.797 ± 0.575 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 8 | `512x512` | - | 24.772 ± 0.086 | 41.464 ± 0.090 | 51.014 ± 3.431 | 76.643 ± 1.416 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 8 | `64x64` | - | 0.532 ± 0.002 | 0.721 ± 0.002 | 0.523 ± 0.003 | 0.513 ± 0.009 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 8 | `1024x1024` | - | 232.390 ± 0.359 | 183.946 ± 1.832 | 241.151 ± 5.550 | 317.319 ± 6.666 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 8 | `256x256` | - | 18.932 ± 0.051 | 14.647 ± 0.077 | 12.093 ± 2.193 | 10.610 ± 0.871 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 8 | `512x512` | - | 49.275 ± 0.097 | 41.599 ± 0.167 | 47.825 ± 0.074 | 76.657 ± 1.232 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 8 | `1024x1024` | - | 123.995 ± 0.208 | 195.442 ± 1.243 | 229.972 ± 4.370 | 326.441 ± 8.764 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 8 | `256x256` | - | 9.578 ± 0.020 | 14.691 ± 0.017 | 9.279 ± 0.026 | 10.702 ± 0.305 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 8 | `512x512` | - | 25.062 ± 0.065 | 41.430 ± 0.040 | 48.717 ± 1.216 | 75.979 ± 1.366 | - | - |
| large | `matmul` | f64 | 8 | `1024x1024` | - | 3.172 ± 0.008 | 3.177 ± 0.007 | 9.152 ± 0.010 | 7.812 ± 0.835 | - | - |
| large | `matmul` | f64 | 8 | `128x128` | - | 0.022 ± 0.000 | 0.022 ± 0.000 | 0.037 ± 0.000 | 0.068 ± 0.010 | - | - |
| large | `matmul` | f64 | 8 | `256x256` | - | 0.075 ± 0.001 | 0.075 ± 0.001 | 0.161 ± 0.002 | 0.256 ± 0.023 | - | - |
| large | `matmul` | f64 | 8 | `512x512` | - | 0.424 ± 0.006 | 0.427 ± 0.006 | 1.589 ± 0.019 | 1.114 ± 0.064 | - | - |
| large | `matmul_rect` | f64 | 8 | `1024x256 * 256x1024` | - | 0.815 ± 0.006 | 0.813 ± 0.002 | 2.343 ± 0.014 | 1.986 ± 0.094 | - | - |
| large | `matmul_rect` | f64 | 8 | `256x1024 * 1024x256` | - | 0.270 ± 0.003 | 0.268 ± 0.004 | 0.538 ± 0.006 | 0.636 ± 0.040 | - | - |
| large | `qr` | f64 | 8 | `1024x1024` | - | 12.644 ± 0.044 | 12.715 ± 0.118 | 32.869 ± 1.150 | 50.093 ± 3.172 | - | - |
| large | `qr` | f64 | 8 | `128x128` | - | 0.325 ± 0.001 | 0.321 ± 0.001 | 0.290 ± 0.001 | 0.568 ± 0.020 | - | - |
| large | `qr` | f64 | 8 | `256x256` | - | 0.764 ± 0.003 | 0.749 ± 0.003 | 1.234 ± 0.004 | 2.524 ± 0.187 | - | - |
| large | `qr` | f64 | 8 | `512x512` | - | 2.817 ± 0.006 | 2.810 ± 0.009 | 7.178 ± 0.019 | 12.841 ± 1.581 | - | - |
| large | `qr` | f64 | 8 | `64x64` | - | 0.087 ± 0.000 | 0.085 ± 0.000 | 0.106 ± 0.000 | 0.077 ± 0.002 | - | - |
| large | `solve` | f64 | 8 | `1024x1024,rhs=1` | - | 3.297 ± 0.010 | 2.960 ± 0.036 | 5.733 ± 0.118 | 12.089 ± 26.709 | - | - |
| large | `solve` | f64 | 8 | `1024x1024,rhs=16` | - | 3.637 ± 0.008 | 3.281 ± 0.043 | 6.093 ± 0.045 | 8.486 ± 48.921 | - | - |
| large | `solve` | f64 | 8 | `1024x1024,rhs=64` | - | 4.698 ± 0.012 | 4.316 ± 0.097 | 7.464 ± 0.052 | 9.162 ± 0.876 | - | - |
| large | `solve` | f64 | 8 | `128x128,rhs=1` | - | 0.073 ± 0.000 | 0.073 ± 0.000 | 0.117 ± 0.000 | 0.108 ± 0.016 | - | - |
| large | `solve` | f64 | 8 | `128x128,rhs=16` | - | 0.090 ± 0.001 | 0.084 ± 0.001 | 0.141 ± 0.002 | 0.186 ± 1.284 | - | - |
| large | `solve` | f64 | 8 | `128x128,rhs=64` | - | 0.143 ± 0.001 | 0.114 ± 0.002 | 0.164 ± 0.002 | 0.207 ± 0.003 | - | - |
| large | `solve` | f64 | 8 | `256x256,rhs=1` | - | 0.231 ± 0.002 | 0.222 ± 0.001 | 0.424 ± 0.004 | 0.754 ± 1.874 | - | - |
| large | `solve` | f64 | 8 | `256x256,rhs=16` | - | 0.277 ± 0.002 | 0.248 ± 0.003 | 0.480 ± 0.005 | 0.749 ± 0.026 | - | - |
| large | `solve` | f64 | 8 | `256x256,rhs=64` | - | 0.411 ± 0.003 | 0.342 ± 0.004 | 0.528 ± 0.050 | 0.799 ± 0.023 | - | - |
| large | `solve` | f64 | 8 | `512x512,rhs=1` | - | 0.849 ± 0.004 | 0.762 ± 0.006 | 1.517 ± 0.013 | 2.221 ± 0.023 | - | - |
| large | `solve` | f64 | 8 | `512x512,rhs=16` | - | 0.992 ± 0.004 | 0.882 ± 0.007 | 1.617 ± 0.010 | 2.654 ± 0.290 | - | - |
| large | `solve` | f64 | 8 | `512x512,rhs=64` | - | 1.468 ± 0.005 | 1.239 ± 0.008 | 2.283 ± 0.038 | 2.755 ± 0.078 | - | - |
| large | `solve` | f64 | 8 | `64x64,rhs=1` | - | 0.026 ± 0.000 | 0.026 ± 0.000 | 0.034 ± 0.000 | 0.032 ± 0.000 | - | - |
| large | `solve` | f64 | 8 | `64x64,rhs=16` | - | 0.032 ± 0.000 | 0.028 ± 0.000 | 0.045 ± 0.001 | 0.085 ± 0.170 | - | - |
| large | `solve` | f64 | 8 | `64x64,rhs=64` | - | 0.057 ± 0.001 | 0.040 ± 0.000 | 0.051 ± 0.001 | 0.082 ± 0.010 | - | - |
| large | `svd` | f64 | 8 | `1024x1024` | - | 116.446 ± 0.613 | 106.619 ± 0.393 | 190.251 ± 4.295 | 283.824 ± 9.080 | - | - |
| large | `svd` | f64 | 8 | `128x128` | - | 1.874 ± 0.005 | 1.869 ± 0.015 | 1.871 ± 0.003 | 2.123 ± 0.016 | - | - |
| large | `svd` | f64 | 8 | `256x256` | - | 9.216 ± 0.029 | 9.209 ± 0.030 | 8.753 ± 0.028 | 9.912 ± 0.404 | - | - |
| large | `svd` | f64 | 8 | `512x512` | - | 23.672 ± 0.072 | 23.630 ± 0.049 | 40.666 ± 0.052 | 69.156 ± 1.401 | - | - |
| large | `svd` | f64 | 8 | `64x64` | - | 0.471 ± 0.000 | 0.470 ± 0.001 | 0.466 ± 0.001 | 0.672 ± 0.182 | - | - |
| small | `eigh` | f64 | 8 | `16x16` | - | 0.024 ± 0.000 | 0.024 ± 0.000 | 0.022 ± 0.000 | 0.030 ± 0.000 | - | - |
| small | `eigh` | f64 | 8 | `2x2` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `eigh` | f64 | 8 | `32x32` | - | 0.078 ± 0.000 | 0.077 ± 0.000 | 0.075 ± 0.000 | 0.083 ± 0.000 | - | - |
| small | `eigh` | f64 | 8 | `4x4` | - | 0.006 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `eigh` | f64 | 8 | `8x8` | - | 0.010 ± 0.000 | 0.009 ± 0.000 | 0.011 ± 0.000 | 0.013 ± 0.000 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 8 | `16x16` | - | 0.003 ± 0.000 | 0.007 ± 0.000 | 0.010 ± 0.000 | 0.099 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 8 | `2x2` | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.009 ± 0.000 | 0.096 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 8 | `32x32` | - | 0.007 ± 0.000 | 0.010 ± 0.000 | 0.015 ± 0.000 | 0.100 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 8 | `4x4` | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.009 ± 0.000 | 0.097 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 8 | `8x8` | - | 0.003 ± 0.000 | 0.007 ± 0.000 | 0.010 ± 0.000 | 0.099 ± 0.001 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 8 | `16x16` | - | 0.134 ± 0.000 | 0.059 ± 0.000 | 0.104 ± 0.002 | 0.028 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 8 | `2x2` | - | 0.091 ± 0.001 | 0.023 ± 0.000 | 0.081 ± 0.002 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 8 | `32x32` | - | 0.266 ± 0.002 | 0.164 ± 0.003 | 0.172 ± 0.004 | 0.091 ± 0.002 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 8 | `4x4` | - | 0.095 ± 0.001 | 0.026 ± 0.000 | 0.082 ± 0.002 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 8 | `8x8` | - | 0.105 ± 0.000 | 0.033 ± 0.000 | 0.087 ± 0.002 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 8 | `16x16` | - | 0.063 ± 0.000 | 0.058 ± 0.000 | 0.088 ± 0.001 | 0.029 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 8 | `2x2` | - | 0.042 ± 0.001 | 0.022 ± 0.000 | 0.068 ± 0.001 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 8 | `32x32` | - | 0.132 ± 0.001 | 0.162 ± 0.002 | 0.148 ± 0.001 | 0.089 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 8 | `4x4` | - | 0.043 ± 0.000 | 0.025 ± 0.000 | 0.070 ± 0.000 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 8 | `8x8` | - | 0.048 ± 0.000 | 0.033 ± 0.000 | 0.074 ± 0.001 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 8 | `16x16` | - | 0.251 ± 0.001 | 0.036 ± 0.000 | 0.148 ± 0.002 | 0.014 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 8 | `2x2` | - | 0.238 ± 0.001 | 0.030 ± 0.000 | 0.137 ± 0.002 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 8 | `32x32` | - | 0.310 ± 0.007 | 0.061 ± 0.000 | 0.226 ± 0.003 | 0.034 ± 0.001 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 8 | `4x4` | - | 0.240 ± 0.001 | 0.030 ± 0.000 | 0.136 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 8 | `8x8` | - | 0.244 ± 0.001 | 0.032 ± 0.000 | 0.138 ± 0.002 | 0.015 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 8 | `16x16` | - | 0.115 ± 0.000 | 0.034 ± 0.000 | 0.115 ± 0.001 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 8 | `2x2` | - | 0.106 ± 0.001 | 0.027 ± 0.000 | 0.107 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 8 | `32x32` | - | 0.167 ± 0.002 | 0.061 ± 0.000 | 0.147 ± 0.001 | 0.036 ± 0.001 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 8 | `4x4` | - | 0.106 ± 0.000 | 0.027 ± 0.000 | 0.108 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 8 | `8x8` | - | 0.110 ± 0.000 | 0.029 ± 0.000 | 0.109 ± 0.001 | 0.014 ± 0.000 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 8 | `16x16` | - | 0.031 ± 0.000 | 0.011 ± 0.000 | 0.031 ± 0.000 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 8 | `2x2` | - | 0.029 ± 0.001 | 0.010 ± 0.000 | 0.028 ± 0.000 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 8 | `32x32` | - | 0.044 ± 0.002 | 0.023 ± 0.000 | 0.040 ± 0.000 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 8 | `4x4` | - | 0.029 ± 0.000 | 0.010 ± 0.000 | 0.029 ± 0.000 | 0.009 ± 0.001 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 8 | `8x8` | - | 0.030 ± 0.000 | 0.011 ± 0.000 | 0.029 ± 0.000 | 0.010 ± 0.001 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 8 | `16x16` | - | 0.279 ± 0.001 | 0.052 ± 0.000 | 0.107 ± 0.002 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 8 | `2x2` | - | 0.259 ± 0.001 | 0.037 ± 0.000 | 0.096 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 8 | `32x32` | - | 0.380 ± 0.007 | 0.102 ± 0.001 | 0.141 ± 0.001 | 0.045 ± 0.108 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 8 | `4x4` | - | 0.261 ± 0.000 | 0.038 ± 0.000 | 0.096 ± 0.001 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 8 | `8x8` | - | 0.265 ± 0.001 | 0.041 ± 0.000 | 0.098 ± 0.002 | 0.014 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 8 | `16x16` | - | 0.107 ± 0.001 | 0.051 ± 0.000 | 0.109 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 8 | `2x2` | - | 0.095 ± 0.001 | 0.036 ± 0.000 | 0.097 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 8 | `32x32` | - | 0.174 ± 0.004 | 0.101 ± 0.001 | 0.156 ± 0.001 | 0.046 ± 0.001 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 8 | `4x4` | - | 0.096 ± 0.001 | 0.037 ± 0.000 | 0.100 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 8 | `8x8` | - | 0.100 ± 0.001 | 0.040 ± 0.000 | 0.102 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 8 | `16x16,rhs=1` | - | 0.047 ± 0.001 | 0.039 ± 0.000 | 0.047 ± 0.000 | 0.015 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 8 | `2x2,rhs=1` | - | 0.044 ± 0.001 | 0.033 ± 0.000 | 0.043 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 8 | `32x32,rhs=1` | - | 0.052 ± 0.001 | 0.050 ± 0.000 | 0.053 ± 0.000 | 0.015 ± 0.001 | - | - |
| small | `grad_sum_solve_backward` | f64 | 8 | `4x4,rhs=1` | - | 0.044 ± 0.001 | 0.033 ± 0.000 | 0.045 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 8 | `8x8,rhs=1` | - | 0.045 ± 0.001 | 0.036 ± 0.000 | 0.045 ± 0.000 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 8 | `16x16,rhs=1` | - | 0.080 ± 0.001 | 0.027 ± 0.000 | 0.219 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 8 | `2x2,rhs=1` | - | 0.074 ± 0.000 | 0.022 ± 0.000 | 0.213 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 8 | `32x32,rhs=1` | - | 0.088 ± 0.001 | 0.033 ± 0.000 | 0.229 ± 0.001 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 8 | `4x4,rhs=1` | - | 0.075 ± 0.001 | 0.023 ± 0.000 | 0.213 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 8 | `8x8,rhs=1` | - | 0.076 ± 0.001 | 0.024 ± 0.000 | 0.214 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 8 | `16x16,rhs=1` | - | 0.046 ± 0.001 | 0.026 ± 0.000 | 0.094 ± 0.001 | 0.014 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 8 | `2x2,rhs=1` | - | 0.044 ± 0.000 | 0.023 ± 0.000 | 0.091 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 8 | `32x32,rhs=1` | - | 0.051 ± 0.001 | 0.033 ± 0.000 | 0.107 ± 0.001 | 0.014 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 8 | `4x4,rhs=1` | - | 0.044 ± 0.000 | 0.023 ± 0.000 | 0.092 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 8 | `8x8,rhs=1` | - | 0.045 ± 0.000 | 0.024 ± 0.000 | 0.092 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 8 | `16x16` | - | 0.071 ± 0.001 | 0.066 ± 0.000 | 0.072 ± 0.000 | 0.047 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 8 | `2x2` | - | 0.034 ± 0.001 | 0.015 ± 0.000 | 0.032 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 8 | `32x32` | - | 0.176 ± 0.001 | 0.209 ± 0.001 | 0.178 ± 0.001 | 0.136 ± 0.002 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 8 | `4x4` | - | 0.036 ± 0.001 | 0.019 ± 0.000 | 0.035 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 8 | `8x8` | - | 0.043 ± 0.000 | 0.029 ± 0.000 | 0.045 ± 0.000 | 0.015 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 8 | `16x16` | - | 0.147 ± 0.001 | 0.067 ± 0.000 | 0.172 ± 0.004 | 0.046 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 8 | `2x2` | - | 0.073 ± 0.001 | 0.016 ± 0.000 | 0.120 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 8 | `32x32` | - | 0.362 ± 0.007 | 0.210 ± 0.001 | 0.295 ± 0.003 | 0.135 ± 0.001 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 8 | `4x4` | - | 0.079 ± 0.000 | 0.020 ± 0.000 | 0.123 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 8 | `8x8` | - | 0.092 ± 0.001 | 0.030 ± 0.000 | 0.137 ± 0.001 | 0.015 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 8 | `16x16` | - | 0.076 ± 0.001 | 0.066 ± 0.000 | 0.116 ± 0.001 | 0.046 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 8 | `2x2` | - | 0.039 ± 0.001 | 0.015 ± 0.000 | 0.075 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 8 | `32x32` | - | 0.187 ± 0.002 | 0.210 ± 0.004 | 0.228 ± 0.003 | 0.135 ± 0.001 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 8 | `4x4` | - | 0.041 ± 0.001 | 0.019 ± 0.000 | 0.077 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 8 | `8x8` | - | 0.049 ± 0.001 | 0.029 ± 0.000 | 0.088 ± 0.001 | 0.015 ± 0.000 | - | - |
| small | `matmul` | f64 | 8 | `16x16` | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.002 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `matmul` | f64 | 8 | `2x2` | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `matmul` | f64 | 8 | `32x32` | - | 0.007 ± 0.000 | 0.007 ± 0.000 | 0.007 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `matmul` | f64 | 8 | `4x4` | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `matmul` | f64 | 8 | `64x64` | - | 0.010 ± 0.000 | 0.010 ± 0.000 | 0.014 ± 0.006 | 0.020 ± 0.006 | - | - |
| small | `matmul` | f64 | 8 | `8x8` | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `qr` | f64 | 8 | `16x16` | - | 0.011 ± 0.000 | 0.010 ± 0.000 | 0.010 ± 0.000 | 0.013 ± 0.000 | - | - |
| small | `qr` | f64 | 8 | `2x2` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `qr` | f64 | 8 | `32x32` | - | 0.027 ± 0.000 | 0.026 ± 0.000 | 0.023 ± 0.000 | 0.024 ± 0.001 | - | - |
| small | `qr` | f64 | 8 | `4x4` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.008 ± 0.000 | - | - |
| small | `qr` | f64 | 8 | `8x8` | - | 0.006 ± 0.000 | 0.005 ± 0.000 | 0.006 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `solve` | f64 | 8 | `16x16,rhs=1` | - | 0.007 ± 0.000 | 0.008 ± 0.000 | 0.013 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `solve` | f64 | 8 | `16x16,rhs=4` | - | 0.007 ± 0.000 | 0.008 ± 0.000 | 0.013 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `solve` | f64 | 8 | `2x2,rhs=1` | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.011 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `solve` | f64 | 8 | `2x2,rhs=4` | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.011 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `solve` | f64 | 8 | `32x32,rhs=1` | - | 0.010 ± 0.000 | 0.011 ± 0.000 | 0.018 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `solve` | f64 | 8 | `32x32,rhs=4` | - | 0.011 ± 0.000 | 0.011 ± 0.000 | 0.020 ± 0.000 | 0.011 ± 0.001 | - | - |
| small | `solve` | f64 | 8 | `4x4,rhs=1` | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.011 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `solve` | f64 | 8 | `4x4,rhs=4` | - | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.011 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `solve` | f64 | 8 | `8x8,rhs=1` | - | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.011 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `solve` | f64 | 8 | `8x8,rhs=4` | - | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.012 ± 0.000 | 0.008 ± 0.000 | - | - |
| small | `svd` | f64 | 8 | `16x16` | - | 0.041 ± 0.000 | 0.040 ± 0.000 | 0.044 ± 0.000 | 0.048 ± 0.000 | - | - |
| small | `svd` | f64 | 8 | `2x2` | - | 0.006 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.010 ± 0.000 | - | - |
| small | `svd` | f64 | 8 | `32x32` | - | 0.135 ± 0.000 | 0.134 ± 0.000 | 0.147 ± 0.000 | 0.134 ± 0.000 | - | - |
| small | `svd` | f64 | 8 | `4x4` | - | 0.008 ± 0.000 | 0.007 ± 0.000 | 0.010 ± 0.000 | 0.012 ± 0.000 | - | - |
| small | `svd` | f64 | 8 | `8x8` | - | 0.014 ± 0.000 | 0.014 ± 0.000 | 0.017 ± 0.000 | 0.019 ± 0.000 | - | - |

### Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`16x16xbatch1024 (native batch layout)`): `tenferro-eager` is 25.9x faster than the slowest successful cell (`jax-cpu`, 0.814 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`16x16xbatch1024 (native batch layout)`): `tenferro-trace` is 25.0x faster than the slowest successful cell (`jax-cpu`, 0.814 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`16x16xbatch16 (native batch layout)`): `tenferro-eager` is 13.6x faster than the slowest successful cell (`jax-cpu`, 0.100 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`16x16xbatch16 (native batch layout)`): `tenferro-trace` is 12.8x faster than the slowest successful cell (`jax-cpu`, 0.100 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`16x16xbatch256 (native batch layout)`): `tenferro-eager` is 12.6x faster than the slowest successful cell (`jax-cpu`, 0.170 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`16x16xbatch256 (native batch layout)`): `tenferro-trace` is 12.8x faster than the slowest successful cell (`jax-cpu`, 0.170 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`16x16xbatch64 (native batch layout)`): `tenferro-eager` is 11.9x faster than the slowest successful cell (`jax-cpu`, 0.105 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`16x16xbatch64 (native batch layout)`): `tenferro-trace` is 11.7x faster than the slowest successful cell (`jax-cpu`, 0.105 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`2x2xbatch1024 (native batch layout)`): `tenferro-eager` is 22.3x faster than the slowest successful cell (`jax-cpu`, 0.100 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`2x2xbatch1024 (native batch layout)`): `tenferro-trace` is 21.9x faster than the slowest successful cell (`jax-cpu`, 0.100 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`2x2xbatch16 (native batch layout)`): `tenferro-eager` is 33.4x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`2x2xbatch16 (native batch layout)`): `tenferro-trace` is 29.2x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`2x2xbatch256 (native batch layout)`): `tenferro-eager` is 29.2x faster than the slowest successful cell (`jax-cpu`, 0.099 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`2x2xbatch256 (native batch layout)`): `tenferro-trace` is 26.7x faster than the slowest successful cell (`jax-cpu`, 0.099 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`2x2xbatch64 (native batch layout)`): `tenferro-eager` is 31.0x faster than the slowest successful cell (`jax-cpu`, 0.099 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`2x2xbatch64 (native batch layout)`): `tenferro-trace` is 28.0x faster than the slowest successful cell (`jax-cpu`, 0.099 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`4x4xbatch1024 (native batch layout)`): `tenferro-eager` is 19.0x faster than the slowest successful cell (`jax-cpu`, 0.183 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`4x4xbatch1024 (native batch layout)`): `tenferro-trace` is 18.4x faster than the slowest successful cell (`jax-cpu`, 0.183 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`4x4xbatch16 (native batch layout)`): `tenferro-eager` is 29.5x faster than the slowest successful cell (`jax-cpu`, 0.099 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`4x4xbatch16 (native batch layout)`): `tenferro-trace` is 26.8x faster than the slowest successful cell (`jax-cpu`, 0.099 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`4x4xbatch256 (native batch layout)`): `tenferro-eager` is 13.2x faster than the slowest successful cell (`jax-cpu`, 0.100 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`4x4xbatch256 (native batch layout)`): `tenferro-trace` is 13.3x faster than the slowest successful cell (`jax-cpu`, 0.100 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`4x4xbatch64 (native batch layout)`): `tenferro-eager` is 23.7x faster than the slowest successful cell (`jax-cpu`, 0.099 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`4x4xbatch64 (native batch layout)`): `tenferro-trace` is 22.0x faster than the slowest successful cell (`jax-cpu`, 0.099 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`8x8xbatch1024 (native batch layout)`): `tenferro-eager` is 13.9x faster than the slowest successful cell (`jax-cpu`, 0.292 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`8x8xbatch1024 (native batch layout)`): `tenferro-trace` is 14.1x faster than the slowest successful cell (`jax-cpu`, 0.292 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`8x8xbatch16 (native batch layout)`): `tenferro-eager` is 21.1x faster than the slowest successful cell (`jax-cpu`, 0.100 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`8x8xbatch16 (native batch layout)`): `tenferro-trace` is 19.7x faster than the slowest successful cell (`jax-cpu`, 0.100 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`8x8xbatch64 (native batch layout)`): `tenferro-eager` is 11.8x faster than the slowest successful cell (`jax-cpu`, 0.100 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`8x8xbatch64 (native batch layout)`): `tenferro-trace` is 11.3x faster than the slowest successful cell (`jax-cpu`, 0.100 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=8, shape=`16x16xbatch1024 (native batch layout)`): `tenferro-eager` is 29.0x faster than the slowest successful cell (`pytorch-cpu`, 6.536 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=8, shape=`16x16xbatch1024 (native batch layout)`): `tenferro-trace` is 51.6x faster than the slowest successful cell (`pytorch-cpu`, 6.536 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=8, shape=`16x16xbatch256 (native batch layout)`): `tenferro-eager` is 16.2x faster than the slowest successful cell (`pytorch-cpu`, 1.683 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=8, shape=`16x16xbatch256 (native batch layout)`): `tenferro-trace` is 30.7x faster than the slowest successful cell (`pytorch-cpu`, 1.683 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=8, shape=`16x16xbatch64 (native batch layout)`): `tenferro-trace` is 14.5x faster than the slowest successful cell (`pytorch-cpu`, 0.452 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=8, shape=`4x4xbatch1024 (native batch layout)`): `tenferro-trace` is 15.9x faster than the slowest successful cell (`jax-cpu`, 0.530 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=8, shape=`8x8xbatch1024 (native batch layout)`): `tenferro-eager` is 37.8x faster than the slowest successful cell (`pytorch-cpu`, 4.837 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=8, shape=`8x8xbatch1024 (native batch layout)`): `tenferro-trace` is 62.4x faster than the slowest successful cell (`pytorch-cpu`, 4.837 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=8, shape=`8x8xbatch256 (native batch layout)`): `tenferro-eager` is 19.1x faster than the slowest successful cell (`pytorch-cpu`, 1.274 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=8, shape=`8x8xbatch256 (native batch layout)`): `tenferro-trace` is 34.8x faster than the slowest successful cell (`pytorch-cpu`, 1.274 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=8, shape=`8x8xbatch64 (native batch layout)`): `tenferro-trace` is 12.8x faster than the slowest successful cell (`pytorch-cpu`, 0.360 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=8, shape=`16x16`): `tenferro-eager` is 28.8x faster than the slowest successful cell (`jax-cpu`, 0.099 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=8, shape=`16x16`): `tenferro-trace` is 14.9x faster than the slowest successful cell (`jax-cpu`, 0.099 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=8, shape=`2x2`): `pytorch-cpu` is 10.3x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=8, shape=`2x2`): `tenferro-eager` is 31.7x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=8, shape=`2x2`): `tenferro-trace` is 15.8x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=8, shape=`32x32`): `tenferro-eager` is 13.7x faster than the slowest successful cell (`jax-cpu`, 0.100 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=8, shape=`4x4`): `pytorch-cpu` is 10.3x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=8, shape=`4x4`): `tenferro-eager` is 31.6x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=8, shape=`4x4`): `tenferro-trace` is 15.3x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=8, shape=`8x8`): `pytorch-cpu` is 10.2x faster than the slowest successful cell (`jax-cpu`, 0.099 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=8, shape=`8x8`): `tenferro-eager` is 30.0x faster than the slowest successful cell (`jax-cpu`, 0.099 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=8, shape=`8x8`): `tenferro-trace` is 15.2x faster than the slowest successful cell (`jax-cpu`, 0.099 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_eigh_jvp` (f64, threads=8, shape=`2x2`): `jax-cpu` is 11.3x faster than the slowest successful cell (`tenferro-eager`, 0.091 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=8, shape=`16x16`): `jax-cpu` is 17.8x faster than the slowest successful cell (`tenferro-eager`, 0.251 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=8, shape=`2x2`): `jax-cpu` is 25.1x faster than the slowest successful cell (`tenferro-eager`, 0.238 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=8, shape=`4x4`): `jax-cpu` is 23.1x faster than the slowest successful cell (`tenferro-eager`, 0.240 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=8, shape=`8x8`): `jax-cpu` is 16.2x faster than the slowest successful cell (`tenferro-eager`, 0.244 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=8, shape=`2x2`): `jax-cpu` is 11.5x faster than the slowest successful cell (`pytorch-cpu`, 0.107 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=8, shape=`4x4`): `jax-cpu` is 10.5x faster than the slowest successful cell (`pytorch-cpu`, 0.108 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=8, shape=`16x16`): `jax-cpu` is 21.4x faster than the slowest successful cell (`tenferro-eager`, 0.279 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=8, shape=`2x2`): `jax-cpu` is 28.7x faster than the slowest successful cell (`tenferro-eager`, 0.259 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=8, shape=`4x4`): `jax-cpu` is 24.8x faster than the slowest successful cell (`tenferro-eager`, 0.261 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=8, shape=`8x8`): `jax-cpu` is 19.1x faster than the slowest successful cell (`tenferro-eager`, 0.265 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=8, shape=`2x2`): `jax-cpu` is 11.3x faster than the slowest successful cell (`pytorch-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=8, shape=`16x16,rhs=1`): `jax-cpu` is 17.9x faster than the slowest successful cell (`pytorch-cpu`, 0.219 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=8, shape=`2x2,rhs=1`): `jax-cpu` is 23.2x faster than the slowest successful cell (`pytorch-cpu`, 0.213 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=8, shape=`32x32,rhs=1`): `jax-cpu` is 18.3x faster than the slowest successful cell (`pytorch-cpu`, 0.229 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=8, shape=`4x4,rhs=1`): `jax-cpu` is 22.9x faster than the slowest successful cell (`pytorch-cpu`, 0.213 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=8, shape=`8x8,rhs=1`): `jax-cpu` is 21.2x faster than the slowest successful cell (`pytorch-cpu`, 0.214 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_jvp` (f64, threads=8, shape=`2x2`): `jax-cpu` is 13.2x faster than the slowest successful cell (`pytorch-cpu`, 0.120 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_jvp` (f64, threads=8, shape=`4x4`): `jax-cpu` is 10.5x faster than the slowest successful cell (`pytorch-cpu`, 0.123 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

### Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

No cell exceeded the conservative physical bound by more than 10x.
