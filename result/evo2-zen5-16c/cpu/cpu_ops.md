# CPU Benchmark Results

- Target profile: `evo2-zen5-16c`
- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`
- Benchmark commit: `095725c5f9f4898ca9eab0a08d28fd04093d2093`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/evo2-zen5-16c/cpu/einsum/20261221_093411/cpu_ops_report.md`.


- Suite: `cpu/cpu_ops`
- Target profile: `evo2-zen5-16c`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/evo2-zen5-16c/cpu/einsum/20261221_093411/run.yaml`
- Timestamp: `2026-12-21T00:34:11.174469+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one CPU ops run under `data/results/evo2-zen5-16c/cpu/einsum/20261221_093411`.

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
  - linked BLAS/LAPACK libs: `/home/shinaoka/work/evo2-refresh-495-527-2026-12-21/checkout/.venv/lib/python3.12/site-packages/torch/lib/libgomp.so.1`
- JAX: dot backend `xla_cpu`, version `0.10.1`, jaxlib `0.10.1`, default backend `cpu`, LAPACK provider `none_detected`


- CSV: `data/results/evo2-zen5-16c/cpu/einsum/20261221_093411/cpu_ops_t1_20261221_093411.csv`

### CPU Benchmark Items

Small rows use time/memory-bounded batches, normalized per operation. Tenferro eager/trace share a CPU execution scope outside timing. Eager primal and backward rows reuse a borrowed session entered before sampling. A backward row times the forward pass plus `EagerTensor::backward` run through that session's engine, one operation per sample; its gradients are checked against scalar references before timing, and accumulated gradients are cleared after every sample, outside timing. Raw JSONL records contain batch durations and operation counts.

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| batched | `batched_eigh` | f64 | 1 | `16x16xbatch1024 (native batch layout)` | - | 18.998 ± 0.020 | 18.919 ± 0.012 | 18.150 ± 0.021 | 22.883 ± 0.058 | - | - |
| batched | `batched_eigh` | f64 | 1 | `16x16xbatch16 (native batch layout)` | - | 0.290 ± 0.000 | 0.288 ± 0.000 | 0.272 ± 0.000 | 0.355 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 1 | `16x16xbatch256 (native batch layout)` | - | 4.790 ± 0.002 | 4.721 ± 0.010 | 4.544 ± 0.006 | 5.784 ± 0.014 | - | - |
| batched | `batched_eigh` | f64 | 1 | `16x16xbatch64 (native batch layout)` | - | 1.179 ± 0.001 | 1.171 ± 0.002 | 1.115 ± 0.002 | 1.429 ± 0.002 | - | - |
| batched | `batched_eigh` | f64 | 1 | `2x2xbatch1024 (native batch layout)` | - | 0.391 ± 0.000 | 0.390 ± 0.000 | 0.331 ± 0.001 | 0.288 ± 0.001 | - | - |
| batched | `batched_eigh` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.010 ± 0.000 | 0.009 ± 0.000 | 0.011 ± 0.000 | 0.011 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 1 | `2x2xbatch256 (native batch layout)` | - | 0.101 ± 0.000 | 0.100 ± 0.000 | 0.087 ± 0.000 | 0.075 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.028 ± 0.000 | 0.027 ± 0.000 | 0.026 ± 0.000 | 0.021 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 1 | `4x4xbatch1024 (native batch layout)` | - | 1.783 ± 0.002 | 1.780 ± 0.001 | 1.758 ± 0.002 | 1.762 ± 0.010 | - | - |
| batched | `batched_eigh` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.031 ± 0.000 | 0.030 ± 0.000 | 0.033 ± 0.000 | 0.035 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 1 | `4x4xbatch256 (native batch layout)` | - | 0.448 ± 0.000 | 0.446 ± 0.000 | 0.444 ± 0.000 | 0.441 ± 0.002 | - | - |
| batched | `batched_eigh` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.115 ± 0.000 | 0.114 ± 0.000 | 0.115 ± 0.000 | 0.113 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 1 | `8x8xbatch1024 (native batch layout)` | - | 5.215 ± 0.005 | 5.202 ± 0.007 | 5.267 ± 0.010 | 5.947 ± 0.014 | - | - |
| batched | `batched_eigh` | f64 | 1 | `8x8xbatch16 (native batch layout)` | - | 0.083 ± 0.000 | 0.082 ± 0.000 | 0.087 ± 0.000 | 0.096 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 1 | `8x8xbatch256 (native batch layout)` | - | 1.306 ± 0.001 | 1.307 ± 0.002 | 1.324 ± 0.002 | 1.482 ± 0.002 | - | - |
| batched | `batched_eigh` | f64 | 1 | `8x8xbatch64 (native batch layout)` | - | 0.327 ± 0.000 | 0.328 ± 0.000 | 0.333 ± 0.000 | 0.373 ± 0.000 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `16x16xbatch1024 (native batch layout)` | - | 0.238 ± 0.004 | 0.240 ± 0.002 | 0.686 ± 0.015 | 0.547 ± 0.016 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `16x16xbatch16 (native batch layout)` | - | 0.006 ± 0.000 | 0.006 ± 0.000 | 0.020 ± 0.000 | 0.096 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `16x16xbatch256 (native batch layout)` | - | 0.062 ± 0.001 | 0.059 ± 0.001 | 0.172 ± 0.002 | 0.142 ± 0.002 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `16x16xbatch64 (native batch layout)` | - | 0.017 ± 0.000 | 0.017 ± 0.000 | 0.050 ± 0.000 | 0.101 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `2x2xbatch1024 (native batch layout)` | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.029 ± 0.000 | 0.096 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.010 ± 0.000 | 0.093 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `2x2xbatch256 (native batch layout)` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.014 ± 0.000 | 0.097 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.011 ± 0.000 | 0.095 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `4x4xbatch1024 (native batch layout)` | - | 0.021 ± 0.000 | 0.019 ± 0.000 | 0.107 ± 0.000 | 0.102 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.011 ± 0.000 | 0.096 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `4x4xbatch256 (native batch layout)` | - | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.035 ± 0.000 | 0.096 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.016 ± 0.000 | 0.096 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `8x8xbatch1024 (native batch layout)` | - | 0.110 ± 0.000 | 0.111 ± 0.004 | 0.158 ± 0.001 | 0.133 ± 0.002 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `8x8xbatch16 (native batch layout)` | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.012 ± 0.000 | 0.096 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `8x8xbatch256 (native batch layout)` | - | 0.029 ± 0.000 | 0.029 ± 0.000 | 0.046 ± 0.000 | 0.101 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `8x8xbatch64 (native batch layout)` | - | 0.009 ± 0.000 | 0.009 ± 0.000 | 0.019 ± 0.000 | 0.097 ± 0.001 | - | - |
| batched | `batched_qr` | f64 | 1 | `16x16xbatch1024 (native batch layout)` | - | 4.335 ± 0.008 | 4.338 ± 0.006 | 3.850 ± 0.021 | 5.522 ± 0.032 | - | - |
| batched | `batched_qr` | f64 | 1 | `16x16xbatch16 (native batch layout)` | - | 0.072 ± 0.000 | 0.071 ± 0.000 | 0.064 ± 0.000 | 0.089 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 1 | `16x16xbatch256 (native batch layout)` | - | 1.097 ± 0.001 | 1.094 ± 0.002 | 0.973 ± 0.006 | 1.415 ± 0.003 | - | - |
| batched | `batched_qr` | f64 | 1 | `16x16xbatch64 (native batch layout)` | - | 0.276 ± 0.000 | 0.272 ± 0.000 | 0.246 ± 0.001 | 0.345 ± 0.001 | - | - |
| batched | `batched_qr` | f64 | 1 | `2x2xbatch1024 (native batch layout)` | - | 0.234 ± 0.005 | 0.235 ± 0.000 | 0.162 ± 0.000 | 0.219 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.007 ± 0.000 | 0.006 ± 0.000 | 0.006 ± 0.000 | 0.010 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 1 | `2x2xbatch256 (native batch layout)` | - | 0.061 ± 0.000 | 0.061 ± 0.000 | 0.044 ± 0.000 | 0.057 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.018 ± 0.000 | 0.017 ± 0.000 | 0.014 ± 0.000 | 0.021 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 1 | `4x4xbatch1024 (native batch layout)` | - | 0.534 ± 0.001 | 0.534 ± 0.002 | 0.444 ± 0.001 | 0.644 ± 0.001 | - | - |
| batched | `batched_qr` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.012 ± 0.000 | 0.011 ± 0.000 | 0.011 ± 0.000 | 0.017 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 1 | `4x4xbatch256 (native batch layout)` | - | 0.136 ± 0.000 | 0.136 ± 0.000 | 0.114 ± 0.000 | 0.163 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.037 ± 0.000 | 0.037 ± 0.000 | 0.032 ± 0.000 | 0.043 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 1 | `8x8xbatch1024 (native batch layout)` | - | 1.500 ± 0.009 | 1.507 ± 0.006 | 1.134 ± 0.003 | 1.828 ± 0.004 | - | - |
| batched | `batched_qr` | f64 | 1 | `8x8xbatch16 (native batch layout)` | - | 0.027 ± 0.000 | 0.027 ± 0.000 | 0.022 ± 0.000 | 0.032 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 1 | `8x8xbatch256 (native batch layout)` | - | 0.381 ± 0.003 | 0.376 ± 0.001 | 0.287 ± 0.000 | 0.455 ± 0.001 | - | - |
| batched | `batched_qr` | f64 | 1 | `8x8xbatch64 (native batch layout)` | - | 0.098 ± 0.000 | 0.098 ± 0.000 | 0.075 ± 0.000 | 0.117 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `16x16xbatch1024 (native batch layout),rhs=1` | - | 1.591 ± 0.013 | 1.491 ± 0.008 | 1.249 ± 0.005 | 1.894 ± 0.005 | - | - |
| batched | `batched_solve` | f64 | 1 | `16x16xbatch16 (native batch layout),rhs=1` | - | 0.030 ± 0.000 | 0.027 ± 0.000 | 0.032 ± 0.000 | 0.038 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `16x16xbatch256 (native batch layout),rhs=1` | - | 0.412 ± 0.008 | 0.374 ± 0.002 | 0.322 ± 0.001 | 0.474 ± 0.003 | - | - |
| batched | `batched_solve` | f64 | 1 | `16x16xbatch64 (native batch layout),rhs=1` | - | 0.105 ± 0.000 | 0.096 ± 0.000 | 0.090 ± 0.000 | 0.122 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `2x2xbatch1024 (native batch layout),rhs=1` | - | 0.149 ± 0.000 | 0.114 ± 0.000 | 0.070 ± 0.000 | 0.216 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.007 ± 0.000 | 0.005 ± 0.000 | 0.013 ± 0.000 | 0.010 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `2x2xbatch256 (native batch layout),rhs=1` | - | 0.041 ± 0.000 | 0.031 ± 0.000 | 0.027 ± 0.000 | 0.057 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.014 ± 0.000 | 0.011 ± 0.000 | 0.016 ± 0.000 | 0.017 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `4x4xbatch1024 (native batch layout),rhs=1` | - | 0.217 ± 0.000 | 0.186 ± 0.001 | 0.101 ± 0.000 | 0.315 ± 0.001 | - | - |
| batched | `batched_solve` | f64 | 1 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.008 ± 0.000 | 0.007 ± 0.000 | 0.014 ± 0.000 | 0.013 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `4x4xbatch256 (native batch layout),rhs=1` | - | 0.058 ± 0.000 | 0.050 ± 0.000 | 0.035 ± 0.000 | 0.082 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.018 ± 0.000 | 0.015 ± 0.000 | 0.019 ± 0.000 | 0.025 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `8x8xbatch1024 (native batch layout),rhs=1` | - | 0.565 ± 0.001 | 0.525 ± 0.001 | 0.359 ± 0.001 | 0.659 ± 0.002 | - | - |
| batched | `batched_solve` | f64 | 1 | `8x8xbatch16 (native batch layout),rhs=1` | - | 0.014 ± 0.000 | 0.012 ± 0.000 | 0.018 ± 0.000 | 0.015 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `8x8xbatch256 (native batch layout),rhs=1` | - | 0.144 ± 0.000 | 0.132 ± 0.000 | 0.100 ± 0.000 | 0.166 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `8x8xbatch64 (native batch layout),rhs=1` | - | 0.040 ± 0.000 | 0.036 ± 0.000 | 0.034 ± 0.000 | 0.047 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 1 | `16x16xbatch1024 (native batch layout)` | - | 32.548 ± 0.011 | 32.696 ± 0.026 | 39.999 ± 0.076 | 40.069 ± 0.064 | - | - |
| batched | `batched_svd` | f64 | 1 | `16x16xbatch16 (native batch layout)` | - | 0.504 ± 0.001 | 0.507 ± 0.001 | 0.613 ± 0.000 | 0.630 ± 0.001 | - | - |
| batched | `batched_svd` | f64 | 1 | `16x16xbatch256 (native batch layout)` | - | 8.134 ± 0.004 | 8.150 ± 0.007 | 10.023 ± 0.009 | 10.023 ± 0.007 | - | - |
| batched | `batched_svd` | f64 | 1 | `16x16xbatch64 (native batch layout)` | - | 2.034 ± 0.002 | 2.041 ± 0.002 | 2.491 ± 0.005 | 2.512 ± 0.005 | - | - |
| batched | `batched_svd` | f64 | 1 | `2x2xbatch1024 (native batch layout)` | - | 0.901 ± 0.001 | 0.900 ± 0.001 | 0.953 ± 0.002 | 1.038 ± 0.013 | - | - |
| batched | `batched_svd` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.018 ± 0.000 | 0.017 ± 0.000 | 0.021 ± 0.000 | 0.025 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 1 | `2x2xbatch256 (native batch layout)` | - | 0.229 ± 0.000 | 0.228 ± 0.000 | 0.242 ± 0.000 | 0.262 ± 0.003 | - | - |
| batched | `batched_svd` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.061 ± 0.000 | 0.060 ± 0.000 | 0.065 ± 0.000 | 0.073 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 1 | `4x4xbatch1024 (native batch layout)` | - | 2.922 ± 0.002 | 2.921 ± 0.004 | 3.624 ± 0.003 | 3.364 ± 0.009 | - | - |
| batched | `batched_svd` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.049 ± 0.000 | 0.048 ± 0.000 | 0.062 ± 0.000 | 0.061 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 1 | `4x4xbatch256 (native batch layout)` | - | 0.734 ± 0.000 | 0.732 ± 0.000 | 0.914 ± 0.005 | 0.844 ± 0.002 | - | - |
| batched | `batched_svd` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.187 ± 0.000 | 0.186 ± 0.000 | 0.231 ± 0.000 | 0.212 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 1 | `8x8xbatch1024 (native batch layout)` | - | 9.005 ± 0.010 | 9.029 ± 0.004 | 12.240 ± 0.011 | 10.733 ± 0.038 | - | - |
| batched | `batched_svd` | f64 | 1 | `8x8xbatch16 (native batch layout)` | - | 0.143 ± 0.000 | 0.142 ± 0.000 | 0.196 ± 0.000 | 0.171 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 1 | `8x8xbatch256 (native batch layout)` | - | 2.254 ± 0.003 | 2.250 ± 0.001 | 3.071 ± 0.004 | 2.693 ± 0.004 | - | - |
| batched | `batched_svd` | f64 | 1 | `8x8xbatch64 (native batch layout)` | - | 0.565 ± 0.000 | 0.565 ± 0.000 | 0.769 ± 0.001 | 0.676 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `16x16xbatch1024 (native batch layout)` | - | 0.951 ± 0.002 | 0.859 ± 0.004 | 6.524 ± 0.024 | 1.749 ± 0.007 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `16x16xbatch16 (native batch layout)` | - | 0.031 ± 0.001 | 0.021 ± 0.000 | 0.173 ± 0.001 | 0.029 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `16x16xbatch256 (native batch layout)` | - | 0.247 ± 0.002 | 0.209 ± 0.001 | 1.652 ± 0.008 | 0.410 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `16x16xbatch64 (native batch layout)` | - | 0.070 ± 0.001 | 0.057 ± 0.000 | 0.481 ± 0.002 | 0.104 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `2x2xbatch1024 (native batch layout)` | - | 0.024 ± 0.000 | 0.014 ± 0.000 | 0.125 ± 0.000 | 0.018 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.017 ± 0.000 | 0.008 ± 0.000 | 0.068 ± 0.000 | 0.008 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `2x2xbatch256 (native batch layout)` | - | 0.019 ± 0.000 | 0.009 ± 0.000 | 0.082 ± 0.001 | 0.013 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.018 ± 0.000 | 0.008 ± 0.000 | 0.070 ± 0.001 | 0.013 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `4x4xbatch1024 (native batch layout)` | - | 0.089 ± 0.000 | 0.071 ± 0.000 | 0.370 ± 0.001 | 0.358 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.018 ± 0.000 | 0.009 ± 0.000 | 0.071 ± 0.000 | 0.013 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `4x4xbatch256 (native batch layout)` | - | 0.035 ± 0.001 | 0.024 ± 0.000 | 0.142 ± 0.000 | 0.092 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.022 ± 0.000 | 0.012 ± 0.000 | 0.087 ± 0.000 | 0.026 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `8x8xbatch1024 (native batch layout)` | - | 0.404 ± 0.003 | 0.374 ± 0.000 | 4.639 ± 0.019 | 0.618 ± 0.004 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `8x8xbatch16 (native batch layout)` | - | 0.023 ± 0.000 | 0.014 ± 0.000 | 0.142 ± 0.000 | 0.014 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `8x8xbatch256 (native batch layout)` | - | 0.112 ± 0.001 | 0.097 ± 0.000 | 1.219 ± 0.002 | 0.157 ± 0.002 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `8x8xbatch64 (native batch layout)` | - | 0.041 ± 0.000 | 0.031 ± 0.000 | 0.359 ± 0.001 | 0.042 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `16x16xbatch1024 (native batch layout),rhs=1` | - | 2.167 ± 0.010 | 5.616 ± 0.034 | 2.717 ± 0.233 | 3.182 ± 0.010 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `16x16xbatch16 (native batch layout),rhs=1` | - | 0.058 ± 0.001 | 0.107 ± 0.001 | 0.089 ± 0.000 | 0.060 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `16x16xbatch256 (native batch layout),rhs=1` | - | 0.560 ± 0.005 | 1.403 ± 0.005 | 0.674 ± 0.002 | 0.790 ± 0.002 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `16x16xbatch64 (native batch layout),rhs=1` | - | 0.156 ± 0.002 | 0.365 ± 0.001 | 0.209 ± 0.001 | 0.206 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `2x2xbatch1024 (native batch layout),rhs=1` | - | 0.268 ± 0.002 | 0.525 ± 0.000 | 0.148 ± 0.000 | 0.448 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.028 ± 0.000 | 0.028 ± 0.000 | 0.049 ± 0.000 | 0.018 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `2x2xbatch256 (native batch layout),rhs=1` | - | 0.086 ± 0.001 | 0.147 ± 0.000 | 0.074 ± 0.000 | 0.117 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.040 ± 0.000 | 0.052 ± 0.000 | 0.054 ± 0.000 | 0.034 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `4x4xbatch1024 (native batch layout),rhs=1` | - | 0.354 ± 0.002 | 0.767 ± 0.002 | 0.236 ± 0.001 | 0.639 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.029 ± 0.001 | 0.032 ± 0.000 | 0.052 ± 0.000 | 0.017 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `4x4xbatch256 (native batch layout),rhs=1` | - | 0.106 ± 0.004 | 0.207 ± 0.000 | 0.096 ± 0.000 | 0.165 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.045 ± 0.000 | 0.067 ± 0.000 | 0.061 ± 0.000 | 0.047 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `8x8xbatch1024 (native batch layout),rhs=1` | - | 0.819 ± 0.002 | 2.064 ± 0.004 | 0.844 ± 0.001 | 1.195 ± 0.003 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `8x8xbatch16 (native batch layout),rhs=1` | - | 0.037 ± 0.000 | 0.052 ± 0.000 | 0.060 ± 0.000 | 0.026 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `8x8xbatch256 (native batch layout),rhs=1` | - | 0.222 ± 0.003 | 0.517 ± 0.001 | 0.249 ± 0.001 | 0.307 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `8x8xbatch64 (native batch layout),rhs=1` | - | 0.074 ± 0.000 | 0.145 ± 0.001 | 0.099 ± 0.000 | 0.083 ± 0.000 | - | - |
| large | `eigh` | f64 | 1 | `1024x1024` | - | 102.623 ± 0.118 | 101.283 ± 0.189 | 254.969 ± 0.822 | 177.249 ± 0.996 | - | - |
| large | `eigh` | f64 | 1 | `128x128` | - | 1.169 ± 0.001 | 1.152 ± 0.010 | 1.228 ± 0.002 | 1.160 ± 0.002 | - | - |
| large | `eigh` | f64 | 1 | `256x256` | - | 3.836 ± 0.010 | 3.873 ± 0.124 | 6.540 ± 0.007 | 5.392 ± 0.021 | - | - |
| large | `eigh` | f64 | 1 | `512x512` | - | 17.433 ± 0.019 | 16.925 ± 0.025 | 41.200 ± 0.045 | 33.203 ± 0.037 | - | - |
| large | `eigh` | f64 | 1 | `64x64` | - | 0.255 ± 0.000 | 0.254 ± 0.000 | 0.267 ± 0.000 | 0.292 ± 0.000 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `1024x1024` | - | 263.942 ± 0.701 | 191.351 ± 0.627 | 449.159 ± 3.924 | 287.641 ± 1.632 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `256x256` | - | 8.688 ± 0.245 | 6.742 ± 0.277 | 9.376 ± 0.026 | 7.050 ± 0.037 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `512x512` | - | 42.530 ± 0.100 | 33.317 ± 0.049 | 66.420 ± 1.579 | 47.629 ± 0.036 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `1024x1024` | - | 171.939 ± 0.593 | 190.474 ± 0.415 | 313.671 ± 0.274 | 286.149 ± 3.091 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `256x256` | - | 4.825 ± 0.032 | 6.461 ± 0.008 | 7.583 ± 0.021 | 7.067 ± 0.017 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `512x512` | - | 27.008 ± 0.194 | 33.352 ± 0.041 | 51.389 ± 1.389 | 47.362 ± 0.036 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 1 | `1024x1024` | - | 270.688 ± 0.469 | 132.149 ± 0.088 | 567.456 ± 4.323 | 213.325 ± 0.364 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 1 | `256x256` | - | 5.066 ± 0.013 | 2.865 ± 0.007 | 9.177 ± 0.017 | 3.862 ± 0.008 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 1 | `512x512` | - | 35.685 ± 0.270 | 18.412 ± 0.021 | 83.332 ± 1.478 | 31.691 ± 0.031 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 1 | `1024x1024` | - | 278.705 ± 1.781 | 155.710 ± 0.473 | 284.151 ± 1.106 | 205.558 ± 0.285 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 1 | `256x256` | - | 4.709 ± 0.007 | 3.029 ± 0.040 | 4.914 ± 0.007 | 3.858 ± 0.012 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 1 | `512x512` | - | 35.160 ± 0.050 | 21.264 ± 0.021 | 41.769 ± 1.482 | 30.568 ± 0.052 | - | - |
| large | `grad_sum_matmul` | f64 | 1 | `1024x1024` | - | 23.717 ± 0.012 | 23.842 ± 0.022 | 60.539 ± 0.101 | 51.663 ± 0.051 | - | - |
| large | `grad_sum_matmul` | f64 | 1 | `128x128` | - | 0.053 ± 0.000 | 0.053 ± 0.000 | 0.124 ± 0.001 | 0.120 ± 0.000 | - | - |
| large | `grad_sum_matmul` | f64 | 1 | `256x256` | - | 0.393 ± 0.005 | 0.389 ± 0.000 | 0.867 ± 0.001 | 0.846 ± 0.002 | - | - |
| large | `grad_sum_matmul` | f64 | 1 | `512x512` | - | 2.954 ± 0.002 | 2.953 ± 0.002 | 8.102 ± 0.015 | 6.557 ± 0.008 | - | - |
| large | `grad_sum_matmul` | f64 | 1 | `64x64` | - | 0.010 ± 0.000 | 0.010 ± 0.000 | 0.021 ± 0.000 | 0.023 ± 0.000 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 1 | `1024x1024` | - | 84.969 ± 0.101 | 82.203 ± 0.071 | 170.698 ± 0.711 | 153.563 ± 0.115 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 1 | `128x128` | - | 0.185 ± 0.001 | 0.160 ± 0.000 | 0.398 ± 0.001 | 0.332 ± 0.000 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 1 | `256x256` | - | 1.242 ± 0.002 | 1.205 ± 0.003 | 2.595 ± 0.002 | 2.477 ± 0.001 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 1 | `512x512` | - | 10.398 ± 0.020 | 10.303 ± 0.009 | 22.549 ± 0.138 | 19.469 ± 0.018 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 1 | `64x64` | - | 0.040 ± 0.000 | 0.028 ± 0.000 | 0.081 ± 0.000 | 0.051 ± 0.000 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 1 | `1024x1024` | - | 417.449 ± 0.406 | 226.667 ± 0.361 | 382.031 ± 5.642 | 271.904 ± 0.276 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 1 | `256x256` | - | 7.440 ± 0.038 | 4.852 ± 0.018 | 7.019 ± 0.017 | 5.422 ± 0.057 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 1 | `512x512` | - | 58.359 ± 1.291 | 33.202 ± 0.076 | 62.285 ± 2.231 | 39.429 ± 0.038 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 1 | `1024x1024` | - | 358.314 ± 1.115 | 223.189 ± 0.202 | 381.098 ± 6.967 | 293.486 ± 0.241 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 1 | `256x256` | - | 5.820 ± 0.013 | 4.749 ± 0.039 | 7.052 ± 0.016 | 5.513 ± 0.034 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 1 | `512x512` | - | 46.865 ± 0.027 | 32.980 ± 0.021 | 62.363 ± 1.640 | 44.049 ± 0.044 | - | - |
| large | `grad_sum_solve_backward` | f64 | 1 | `1024x1024,rhs=1` | - | 11.398 ± 0.182 | 33.157 ± 0.020 | 38.277 ± 0.108 | 19.220 ± 0.083 | - | - |
| large | `grad_sum_solve_backward` | f64 | 1 | `128x128,rhs=1` | - | 0.093 ± 0.002 | 0.207 ± 0.002 | 0.169 ± 0.001 | 0.123 ± 0.001 | - | - |
| large | `grad_sum_solve_backward` | f64 | 1 | `256x256,rhs=1` | - | 0.351 ± 0.005 | 0.938 ± 0.001 | 0.736 ± 0.002 | 0.527 ± 0.001 | - | - |
| large | `grad_sum_solve_backward` | f64 | 1 | `512x512,rhs=1` | - | 1.798 ± 0.009 | 5.159 ± 0.006 | 6.140 ± 0.018 | 3.530 ± 0.008 | - | - |
| large | `grad_sum_solve_backward` | f64 | 1 | `64x64,rhs=1` | - | 0.046 ± 0.001 | 0.068 ± 0.000 | 0.073 ± 0.000 | 0.040 ± 0.000 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 1 | `1024x1024,rhs=1` | - | 23.073 ± 0.025 | 22.388 ± 0.028 | 35.336 ± 0.151 | 18.917 ± 0.031 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 1 | `256x256,rhs=1` | - | 0.653 ± 0.002 | 0.609 ± 0.002 | 0.898 ± 0.016 | 0.505 ± 0.022 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 1 | `512x512,rhs=1` | - | 3.515 ± 0.053 | 3.442 ± 0.008 | 6.132 ± 0.020 | 3.384 ± 0.010 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 1 | `1024x1024,rhs=1` | - | 10.936 ± 0.028 | 21.998 ± 0.031 | 62.828 ± 0.360 | 18.508 ± 0.046 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 1 | `256x256,rhs=1` | - | 0.348 ± 0.003 | 0.612 ± 0.003 | 1.315 ± 0.011 | 0.515 ± 0.002 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 1 | `512x512,rhs=1` | - | 1.814 ± 0.010 | 3.403 ± 0.007 | 9.820 ± 0.029 | 3.422 ± 0.017 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 1 | `1024x1024` | - | 397.046 ± 2.413 | 560.529 ± 2.147 | 663.568 ± 2.134 | 579.538 ± 3.061 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 1 | `128x128` | - | 1.926 ± 0.009 | 2.778 ± 0.002 | 2.687 ± 0.005 | 2.206 ± 0.004 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 1 | `256x256` | - | 9.619 ± 0.019 | 14.265 ± 0.016 | 14.323 ± 0.016 | 12.537 ± 0.021 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 1 | `512x512` | - | 61.088 ± 0.130 | 85.945 ± 0.388 | 112.304 ± 0.127 | 98.731 ± 0.182 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 1 | `64x64` | - | 0.499 ± 0.002 | 0.687 ± 0.001 | 0.573 ± 0.003 | 0.488 ± 0.001 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `1024x1024` | - | 771.591 ± 3.080 | 556.527 ± 1.502 | 849.305 ± 7.780 | 569.581 ± 1.746 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `256x256` | - | 18.436 ± 0.032 | 14.231 ± 0.024 | 17.096 ± 0.018 | 12.423 ± 0.033 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `512x512` | - | 119.291 ± 0.727 | 88.881 ± 1.031 | 131.518 ± 1.914 | 98.134 ± 0.299 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `1024x1024` | - | 395.319 ± 1.752 | 559.434 ± 1.878 | 661.290 ± 14.377 | 576.420 ± 6.114 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `256x256` | - | 9.549 ± 0.017 | 14.279 ± 0.021 | 14.354 ± 0.009 | 12.400 ± 0.027 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `512x512` | - | 60.025 ± 2.216 | 86.662 ± 0.218 | 110.800 ± 0.131 | 97.838 ± 0.253 | - | - |
| large | `matmul` | f64 | 1 | `1024x1024` | - | 23.849 ± 0.015 | 23.710 ± 0.008 | 57.653 ± 0.165 | 50.877 ± 0.062 | - | - |
| large | `matmul` | f64 | 1 | `128x128` | - | 0.050 ± 0.000 | 0.050 ± 0.000 | 0.138 ± 0.000 | 0.122 ± 0.001 | - | - |
| large | `matmul` | f64 | 1 | `256x256` | - | 0.382 ± 0.000 | 0.381 ± 0.000 | 0.935 ± 0.002 | 0.883 ± 0.005 | - | - |
| large | `matmul` | f64 | 1 | `512x512` | - | 2.928 ± 0.001 | 2.925 ± 0.001 | 7.830 ± 0.010 | 6.624 ± 0.012 | - | - |
| large | `matmul_rect` | f64 | 1 | `1024x256 * 256x1024` | - | 5.950 ± 0.007 | 5.933 ± 0.004 | 14.181 ± 0.055 | 12.758 ± 0.027 | - | - |
| large | `matmul_rect` | f64 | 1 | `256x1024 * 1024x256` | - | 1.487 ± 0.003 | 1.489 ± 0.003 | 3.428 ± 0.014 | 3.321 ± 0.009 | - | - |
| large | `qr` | f64 | 1 | `1024x1024` | - | 53.337 ± 0.191 | 53.336 ± 0.051 | 137.461 ± 1.080 | 93.018 ± 1.598 | - | - |
| large | `qr` | f64 | 1 | `128x128` | - | 0.269 ± 0.002 | 0.267 ± 0.001 | 0.543 ± 0.001 | 0.466 ± 0.001 | - | - |
| large | `qr` | f64 | 1 | `256x256` | - | 1.455 ± 0.003 | 1.455 ± 0.003 | 3.210 ± 0.008 | 2.162 ± 0.003 | - | - |
| large | `qr` | f64 | 1 | `512x512` | - | 8.541 ± 0.007 | 8.457 ± 0.005 | 24.746 ± 0.021 | 17.789 ± 0.520 | - | - |
| large | `qr` | f64 | 1 | `64x64` | - | 0.060 ± 0.000 | 0.059 ± 0.000 | 0.089 ± 0.000 | 0.076 ± 0.000 | - | - |
| large | `solve` | f64 | 1 | `1024x1024,rhs=1` | - | 10.778 ± 0.013 | 10.426 ± 0.012 | 36.995 ± 0.060 | 18.970 ± 0.031 | - | - |
| large | `solve` | f64 | 1 | `1024x1024,rhs=16` | - | 11.326 ± 0.012 | 10.882 ± 0.009 | 39.095 ± 0.600 | 19.608 ± 0.070 | - | - |
| large | `solve` | f64 | 1 | `1024x1024,rhs=64` | - | 12.978 ± 0.009 | 12.384 ± 0.012 | 42.856 ± 0.082 | 21.680 ± 0.077 | - | - |
| large | `solve` | f64 | 1 | `128x128,rhs=1` | - | 0.065 ± 0.000 | 0.059 ± 0.000 | 0.116 ± 0.001 | 0.103 ± 0.000 | - | - |
| large | `solve` | f64 | 1 | `128x128,rhs=16` | - | 0.081 ± 0.000 | 0.066 ± 0.001 | 0.151 ± 0.001 | 0.194 ± 0.004 | - | - |
| large | `solve` | f64 | 1 | `128x128,rhs=64` | - | 0.136 ± 0.001 | 0.097 ± 0.001 | 0.242 ± 0.002 | 0.286 ± 0.004 | - | - |
| large | `solve` | f64 | 1 | `256x256,rhs=1` | - | 0.306 ± 0.002 | 0.290 ± 0.001 | 0.663 ± 0.002 | 0.479 ± 0.001 | - | - |
| large | `solve` | f64 | 1 | `256x256,rhs=16` | - | 0.352 ± 0.003 | 0.317 ± 0.002 | 0.768 ± 0.007 | 0.624 ± 0.002 | - | - |
| large | `solve` | f64 | 1 | `256x256,rhs=64` | - | 0.512 ± 0.005 | 0.430 ± 0.003 | 1.051 ± 0.006 | 0.869 ± 0.004 | - | - |
| large | `solve` | f64 | 1 | `512x512,rhs=1` | - | 1.776 ± 0.004 | 1.635 ± 0.044 | 5.837 ± 0.005 | 3.397 ± 0.009 | - | - |
| large | `solve` | f64 | 1 | `512x512,rhs=16` | - | 1.944 ± 0.004 | 1.762 ± 0.002 | 6.271 ± 0.012 | 3.615 ± 0.015 | - | - |
| large | `solve` | f64 | 1 | `512x512,rhs=64` | - | 2.483 ± 0.063 | 2.235 ± 0.003 | 7.344 ± 0.014 | 4.300 ± 0.011 | - | - |
| large | `solve` | f64 | 1 | `64x64,rhs=1` | - | 0.020 ± 0.000 | 0.018 ± 0.000 | 0.035 ± 0.000 | 0.030 ± 0.000 | - | - |
| large | `solve` | f64 | 1 | `64x64,rhs=16` | - | 0.026 ± 0.000 | 0.020 ± 0.000 | 0.045 ± 0.000 | 0.050 ± 0.000 | - | - |
| large | `solve` | f64 | 1 | `64x64,rhs=64` | - | 0.049 ± 0.000 | 0.030 ± 0.000 | 0.077 ± 0.000 | 0.137 ± 0.002 | - | - |
| large | `svd` | f64 | 1 | `1024x1024` | - | 348.681 ± 1.887 | 332.599 ± 0.841 | 571.487 ± 3.604 | 457.860 ± 1.751 | - | - |
| large | `svd` | f64 | 1 | `128x128` | - | 1.816 ± 0.002 | 1.809 ± 0.002 | 2.365 ± 0.011 | 2.014 ± 0.007 | - | - |
| large | `svd` | f64 | 1 | `256x256` | - | 8.799 ± 0.032 | 8.874 ± 0.013 | 12.927 ± 0.009 | 10.759 ± 0.030 | - | - |
| large | `svd` | f64 | 1 | `512x512` | - | 54.720 ± 0.069 | 55.172 ± 0.082 | 90.333 ± 0.129 | 82.355 ± 0.052 | - | - |
| large | `svd` | f64 | 1 | `64x64` | - | 0.459 ± 0.001 | 0.460 ± 0.000 | 0.501 ± 0.001 | 0.454 ± 0.001 | - | - |
| small | `eigh` | f64 | 1 | `16x16` | - | 0.021 ± 0.000 | 0.020 ± 0.000 | 0.022 ± 0.000 | 0.030 ± 0.000 | - | - |
| small | `eigh` | f64 | 1 | `2x2` | - | 0.004 ± 0.000 | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `eigh` | f64 | 1 | `32x32` | - | 0.070 ± 0.000 | 0.068 ± 0.000 | 0.071 ± 0.000 | 0.082 ± 0.000 | - | - |
| small | `eigh` | f64 | 1 | `4x4` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `eigh` | f64 | 1 | `8x8` | - | 0.009 ± 0.000 | 0.008 ± 0.000 | 0.010 ± 0.000 | 0.013 ± 0.000 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 1 | `16x16` | - | 0.002 ± 0.000 | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.096 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 1 | `2x2` | - | 0.002 ± 0.000 | 0.005 ± 0.000 | 0.009 ± 0.000 | 0.092 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 1 | `32x32` | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.013 ± 0.000 | 0.096 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 1 | `4x4` | - | 0.002 ± 0.000 | 0.005 ± 0.000 | 0.009 ± 0.000 | 0.093 ± 0.002 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 1 | `8x8` | - | 0.002 ± 0.000 | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.096 ± 0.001 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `16x16` | - | 0.063 ± 0.000 | 0.045 ± 0.000 | 0.101 ± 0.002 | 0.027 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `2x2` | - | 0.027 ± 0.000 | 0.017 ± 0.000 | 0.079 ± 0.001 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `32x32` | - | 0.164 ± 0.001 | 0.123 ± 0.000 | 0.165 ± 0.003 | 0.086 ± 0.001 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `4x4` | - | 0.029 ± 0.000 | 0.019 ± 0.000 | 0.081 ± 0.002 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `8x8` | - | 0.037 ± 0.000 | 0.025 ± 0.000 | 0.086 ± 0.001 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `16x16` | - | 0.041 ± 0.000 | 0.043 ± 0.000 | 0.086 ± 0.001 | 0.028 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `2x2` | - | 0.023 ± 0.000 | 0.015 ± 0.000 | 0.067 ± 0.000 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `32x32` | - | 0.093 ± 0.000 | 0.120 ± 0.000 | 0.142 ± 0.000 | 0.088 ± 0.001 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `4x4` | - | 0.024 ± 0.000 | 0.017 ± 0.000 | 0.069 ± 0.000 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `8x8` | - | 0.028 ± 0.000 | 0.023 ± 0.000 | 0.073 ± 0.000 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 1 | `16x16` | - | 0.076 ± 0.000 | 0.028 ± 0.000 | 0.138 ± 0.002 | 0.014 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 1 | `2x2` | - | 0.064 ± 0.000 | 0.021 ± 0.000 | 0.126 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 1 | `32x32` | - | 0.096 ± 0.000 | 0.044 ± 0.000 | 0.177 ± 0.003 | 0.025 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 1 | `4x4` | - | 0.066 ± 0.000 | 0.022 ± 0.000 | 0.126 ± 0.002 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 1 | `8x8` | - | 0.070 ± 0.000 | 0.023 ± 0.000 | 0.128 ± 0.001 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 1 | `16x16` | - | 0.064 ± 0.000 | 0.027 ± 0.000 | 0.108 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 1 | `2x2` | - | 0.055 ± 0.000 | 0.020 ± 0.000 | 0.100 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 1 | `32x32` | - | 0.084 ± 0.000 | 0.043 ± 0.000 | 0.137 ± 0.001 | 0.026 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 1 | `4x4` | - | 0.056 ± 0.000 | 0.021 ± 0.000 | 0.102 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 1 | `8x8` | - | 0.059 ± 0.000 | 0.022 ± 0.000 | 0.103 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 1 | `16x16` | - | 0.018 ± 0.000 | 0.009 ± 0.000 | 0.030 ± 0.000 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 1 | `2x2` | - | 0.017 ± 0.000 | 0.007 ± 0.000 | 0.027 ± 0.000 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 1 | `32x32` | - | 0.021 ± 0.000 | 0.011 ± 0.000 | 0.039 ± 0.000 | 0.014 ± 0.000 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 1 | `4x4` | - | 0.017 ± 0.000 | 0.007 ± 0.000 | 0.029 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 1 | `8x8` | - | 0.017 ± 0.000 | 0.008 ± 0.000 | 0.028 ± 0.000 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 1 | `16x16` | - | 0.075 ± 0.000 | 0.039 ± 0.000 | 0.100 ± 0.001 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 1 | `2x2` | - | 0.058 ± 0.000 | 0.027 ± 0.000 | 0.090 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 1 | `32x32` | - | 0.113 ± 0.000 | 0.068 ± 0.000 | 0.127 ± 0.001 | 0.033 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 1 | `4x4` | - | 0.061 ± 0.000 | 0.028 ± 0.000 | 0.090 ± 0.002 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 1 | `8x8` | - | 0.065 ± 0.000 | 0.031 ± 0.000 | 0.092 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 1 | `16x16` | - | 0.066 ± 0.000 | 0.039 ± 0.000 | 0.104 ± 0.001 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 1 | `2x2` | - | 0.054 ± 0.000 | 0.028 ± 0.000 | 0.095 ± 0.001 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 1 | `32x32` | - | 0.091 ± 0.000 | 0.068 ± 0.000 | 0.130 ± 0.002 | 0.033 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 1 | `4x4` | - | 0.056 ± 0.000 | 0.029 ± 0.000 | 0.095 ± 0.000 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 1 | `8x8` | - | 0.059 ± 0.000 | 0.032 ± 0.000 | 0.095 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 1 | `16x16,rhs=1` | - | 0.026 ± 0.001 | 0.026 ± 0.000 | 0.046 ± 0.000 | 0.014 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 1 | `2x2,rhs=1` | - | 0.023 ± 0.001 | 0.020 ± 0.000 | 0.042 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 1 | `32x32,rhs=1` | - | 0.029 ± 0.001 | 0.036 ± 0.000 | 0.053 ± 0.000 | 0.015 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 1 | `4x4,rhs=1` | - | 0.023 ± 0.000 | 0.020 ± 0.000 | 0.044 ± 0.000 | 0.011 ± 0.001 | - | - |
| small | `grad_sum_solve_backward` | f64 | 1 | `8x8,rhs=1` | - | 0.024 ± 0.001 | 0.022 ± 0.000 | 0.044 ± 0.000 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 1 | `16x16,rhs=1` | - | 0.031 ± 0.000 | 0.017 ± 0.000 | 0.216 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 1 | `2x2,rhs=1` | - | 0.027 ± 0.000 | 0.014 ± 0.000 | 0.209 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 1 | `32x32,rhs=1` | - | 0.040 ± 0.000 | 0.024 ± 0.000 | 0.229 ± 0.001 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 1 | `4x4,rhs=1` | - | 0.027 ± 0.000 | 0.014 ± 0.000 | 0.210 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 1 | `8x8,rhs=1` | - | 0.028 ± 0.000 | 0.015 ± 0.000 | 0.213 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 1 | `16x16,rhs=1` | - | 0.026 ± 0.000 | 0.017 ± 0.000 | 0.093 ± 0.001 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 1 | `2x2,rhs=1` | - | 0.023 ± 0.000 | 0.014 ± 0.000 | 0.090 ± 0.000 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 1 | `32x32,rhs=1` | - | 0.029 ± 0.000 | 0.024 ± 0.000 | 0.107 ± 0.001 | 0.015 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 1 | `4x4,rhs=1` | - | 0.023 ± 0.000 | 0.014 ± 0.000 | 0.089 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 1 | `8x8,rhs=1` | - | 0.024 ± 0.000 | 0.015 ± 0.000 | 0.090 ± 0.001 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 1 | `16x16` | - | 0.053 ± 0.001 | 0.057 ± 0.000 | 0.071 ± 0.000 | 0.045 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 1 | `2x2` | - | 0.021 ± 0.000 | 0.012 ± 0.000 | 0.031 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 1 | `32x32` | - | 0.149 ± 0.001 | 0.190 ± 0.001 | 0.171 ± 0.000 | 0.134 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 1 | `4x4` | - | 0.023 ± 0.001 | 0.015 ± 0.000 | 0.035 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 1 | `8x8` | - | 0.029 ± 0.000 | 0.025 ± 0.000 | 0.044 ± 0.000 | 0.015 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `16x16` | - | 0.088 ± 0.000 | 0.057 ± 0.000 | 0.169 ± 0.003 | 0.044 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `2x2` | - | 0.025 ± 0.000 | 0.012 ± 0.000 | 0.119 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `32x32` | - | 0.279 ± 0.001 | 0.190 ± 0.001 | 0.287 ± 0.003 | 0.134 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `4x4` | - | 0.029 ± 0.000 | 0.016 ± 0.000 | 0.121 ± 0.002 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `8x8` | - | 0.042 ± 0.000 | 0.026 ± 0.000 | 0.135 ± 0.001 | 0.015 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `16x16` | - | 0.052 ± 0.000 | 0.057 ± 0.000 | 0.117 ± 0.001 | 0.045 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `2x2` | - | 0.021 ± 0.000 | 0.012 ± 0.000 | 0.074 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `32x32` | - | 0.150 ± 0.000 | 0.190 ± 0.000 | 0.220 ± 0.004 | 0.135 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `4x4` | - | 0.023 ± 0.000 | 0.015 ± 0.000 | 0.077 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `8x8` | - | 0.029 ± 0.000 | 0.025 ± 0.000 | 0.088 ± 0.001 | 0.015 ± 0.000 | - | - |
| small | `matmul` | f64 | 1 | `16x16` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `matmul` | f64 | 1 | `2x2` | - | 0.001 ± 0.000 | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.005 ± 0.000 | - | - |
| small | `matmul` | f64 | 1 | `32x32` | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `matmul` | f64 | 1 | `4x4` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.005 ± 0.000 | - | - |
| small | `matmul` | f64 | 1 | `64x64` | - | 0.008 ± 0.000 | 0.009 ± 0.000 | 0.023 ± 0.000 | 0.021 ± 0.001 | - | - |
| small | `matmul` | f64 | 1 | `8x8` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `qr` | f64 | 1 | `16x16` | - | 0.008 ± 0.000 | 0.007 ± 0.000 | 0.008 ± 0.000 | 0.013 ± 0.000 | - | - |
| small | `qr` | f64 | 1 | `2x2` | - | 0.004 ± 0.000 | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `qr` | f64 | 1 | `32x32` | - | 0.019 ± 0.000 | 0.018 ± 0.000 | 0.020 ± 0.000 | 0.021 ± 0.000 | - | - |
| small | `qr` | f64 | 1 | `4x4` | - | 0.004 ± 0.000 | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.008 ± 0.000 | - | - |
| small | `qr` | f64 | 1 | `8x8` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `16x16,rhs=1` | - | 0.006 ± 0.000 | 0.005 ± 0.000 | 0.013 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `16x16,rhs=4` | - | 0.006 ± 0.000 | 0.005 ± 0.000 | 0.013 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `2x2,rhs=1` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.011 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `2x2,rhs=4` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.011 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `32x32,rhs=1` | - | 0.009 ± 0.000 | 0.008 ± 0.000 | 0.018 ± 0.000 | 0.010 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `32x32,rhs=4` | - | 0.010 ± 0.000 | 0.008 ± 0.000 | 0.019 ± 0.000 | 0.012 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `4x4,rhs=1` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.011 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `4x4,rhs=4` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.011 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `8x8,rhs=1` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.011 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `8x8,rhs=4` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.012 ± 0.000 | 0.008 ± 0.000 | - | - |
| small | `svd` | f64 | 1 | `16x16` | - | 0.035 ± 0.000 | 0.034 ± 0.000 | 0.043 ± 0.000 | 0.049 ± 0.000 | - | - |
| small | `svd` | f64 | 1 | `2x2` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.010 ± 0.000 | - | - |
| small | `svd` | f64 | 1 | `32x32` | - | 0.130 ± 0.001 | 0.129 ± 0.000 | 0.139 ± 0.000 | 0.134 ± 0.001 | - | - |
| small | `svd` | f64 | 1 | `4x4` | - | 0.007 ± 0.000 | 0.006 ± 0.000 | 0.009 ± 0.000 | 0.012 ± 0.000 | - | - |
| small | `svd` | f64 | 1 | `8x8` | - | 0.013 ± 0.000 | 0.012 ± 0.000 | 0.017 ± 0.000 | 0.019 ± 0.000 | - | - |

### Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`16x16xbatch16 (native batch layout)`): `tenferro-eager` is 17.3x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`16x16xbatch16 (native batch layout)`): `tenferro-trace` is 15.5x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch1024 (native batch layout)`): `tenferro-eager` is 30.1x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch1024 (native batch layout)`): `tenferro-trace` is 26.1x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch16 (native batch layout)`): `tenferro-eager` is 55.3x faster than the slowest successful cell (`jax-cpu`, 0.093 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch16 (native batch layout)`): `tenferro-trace` is 37.8x faster than the slowest successful cell (`jax-cpu`, 0.093 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch256 (native batch layout)`): `tenferro-eager` is 45.4x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch256 (native batch layout)`): `tenferro-trace` is 33.6x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch64 (native batch layout)`): `tenferro-eager` is 50.8x faster than the slowest successful cell (`jax-cpu`, 0.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch64 (native batch layout)`): `tenferro-trace` is 36.4x faster than the slowest successful cell (`jax-cpu`, 0.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch16 (native batch layout)`): `tenferro-eager` is 47.7x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch16 (native batch layout)`): `tenferro-trace` is 34.4x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch256 (native batch layout)`): `tenferro-eager` is 15.2x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch256 (native batch layout)`): `tenferro-trace` is 14.5x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch64 (native batch layout)`): `tenferro-eager` is 33.3x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch64 (native batch layout)`): `tenferro-trace` is 26.3x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`8x8xbatch16 (native batch layout)`): `tenferro-eager` is 27.8x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`8x8xbatch16 (native batch layout)`): `tenferro-trace` is 22.7x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`8x8xbatch64 (native batch layout)`): `tenferro-eager` is 11.0x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`8x8xbatch64 (native batch layout)`): `tenferro-trace` is 10.4x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=1, shape=`8x8xbatch1024 (native batch layout)`): `tenferro-eager` is 11.5x faster than the slowest successful cell (`pytorch-cpu`, 4.639 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=1, shape=`8x8xbatch1024 (native batch layout)`): `tenferro-trace` is 12.4x faster than the slowest successful cell (`pytorch-cpu`, 4.639 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=1, shape=`8x8xbatch16 (native batch layout)`): `jax-cpu` is 10.1x faster than the slowest successful cell (`pytorch-cpu`, 0.142 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=1, shape=`8x8xbatch16 (native batch layout)`): `tenferro-trace` is 10.4x faster than the slowest successful cell (`pytorch-cpu`, 0.142 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=1, shape=`8x8xbatch256 (native batch layout)`): `tenferro-eager` is 10.9x faster than the slowest successful cell (`pytorch-cpu`, 1.219 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=1, shape=`8x8xbatch256 (native batch layout)`): `tenferro-trace` is 12.5x faster than the slowest successful cell (`pytorch-cpu`, 1.219 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=1, shape=`8x8xbatch64 (native batch layout)`): `tenferro-trace` is 11.8x faster than the slowest successful cell (`pytorch-cpu`, 0.359 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`16x16`): `tenferro-eager` is 45.8x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`16x16`): `tenferro-trace` is 17.7x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`2x2`): `tenferro-eager` is 50.6x faster than the slowest successful cell (`jax-cpu`, 0.092 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`2x2`): `tenferro-trace` is 18.0x faster than the slowest successful cell (`jax-cpu`, 0.092 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`32x32`): `tenferro-eager` is 33.0x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`32x32`): `tenferro-trace` is 15.4x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`4x4`): `pytorch-cpu` is 10.0x faster than the slowest successful cell (`jax-cpu`, 0.093 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`4x4`): `tenferro-eager` is 51.7x faster than the slowest successful cell (`jax-cpu`, 0.093 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`4x4`): `tenferro-trace` is 17.8x faster than the slowest successful cell (`jax-cpu`, 0.093 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`8x8`): `tenferro-eager` is 48.9x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`8x8`): `tenferro-trace` is 17.9x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 13.7x faster than the slowest successful cell (`pytorch-cpu`, 0.126 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=1, shape=`4x4`): `jax-cpu` is 13.3x faster than the slowest successful cell (`pytorch-cpu`, 0.126 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 11.1x faster than the slowest successful cell (`pytorch-cpu`, 0.100 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=1, shape=`4x4`): `jax-cpu` is 10.1x faster than the slowest successful cell (`pytorch-cpu`, 0.102 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 10.2x faster than the slowest successful cell (`pytorch-cpu`, 0.090 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 11.1x faster than the slowest successful cell (`pytorch-cpu`, 0.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`16x16,rhs=1`): `jax-cpu` is 18.2x faster than the slowest successful cell (`pytorch-cpu`, 0.216 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`16x16,rhs=1`): `tenferro-trace` is 12.6x faster than the slowest successful cell (`pytorch-cpu`, 0.216 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`2x2,rhs=1`): `jax-cpu` is 22.9x faster than the slowest successful cell (`pytorch-cpu`, 0.209 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`2x2,rhs=1`): `tenferro-trace` is 14.8x faster than the slowest successful cell (`pytorch-cpu`, 0.209 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`32x32,rhs=1`): `jax-cpu` is 18.3x faster than the slowest successful cell (`pytorch-cpu`, 0.229 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`4x4,rhs=1`): `jax-cpu` is 22.8x faster than the slowest successful cell (`pytorch-cpu`, 0.210 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`4x4,rhs=1`): `tenferro-trace` is 15.2x faster than the slowest successful cell (`pytorch-cpu`, 0.210 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`8x8,rhs=1`): `jax-cpu` is 21.6x faster than the slowest successful cell (`pytorch-cpu`, 0.213 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`8x8,rhs=1`): `tenferro-trace` is 14.0x faster than the slowest successful cell (`pytorch-cpu`, 0.213 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_jvp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 13.3x faster than the slowest successful cell (`pytorch-cpu`, 0.119 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_jvp` (f64, threads=1, shape=`4x4`): `jax-cpu` is 10.8x faster than the slowest successful cell (`pytorch-cpu`, 0.121 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

### Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

No cell exceeded the conservative physical bound by more than 10x.

## Threads: 4

Source report: `data/results/evo2-zen5-16c/cpu/einsum/20261221_101900/cpu_ops_report.md`.


- Suite: `cpu/cpu_ops`
- Target profile: `evo2-zen5-16c`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/evo2-zen5-16c/cpu/einsum/20261221_101900/run.yaml`
- Timestamp: `2026-12-21T01:19:00.336788+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one CPU ops run under `data/results/evo2-zen5-16c/cpu/einsum/20261221_101900`.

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
  - linked BLAS/LAPACK libs: `/home/shinaoka/work/evo2-refresh-495-527-2026-12-21/checkout/.venv/lib/python3.12/site-packages/torch/lib/libgomp.so.1`
- JAX: dot backend `xla_cpu`, version `0.10.1`, jaxlib `0.10.1`, default backend `cpu`, LAPACK provider `none_detected`


- CSV: `data/results/evo2-zen5-16c/cpu/einsum/20261221_101900/cpu_ops_t4_20261221_101900.csv`

### CPU Benchmark Items

Small rows use time/memory-bounded batches, normalized per operation. Tenferro eager/trace share a CPU execution scope outside timing. Eager primal and backward rows reuse a borrowed session entered before sampling. A backward row times the forward pass plus `EagerTensor::backward` run through that session's engine, one operation per sample; its gradients are checked against scalar references before timing, and accumulated gradients are cleared after every sample, outside timing. Raw JSONL records contain batch durations and operation counts.

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| batched | `batched_eigh` | f64 | 4 | `16x16xbatch1024 (native batch layout)` | - | 4.772 ± 0.006 | 4.780 ± 0.009 | 18.081 ± 0.036 | 6.476 ± 5.399 | - | - |
| batched | `batched_eigh` | f64 | 4 | `16x16xbatch16 (native batch layout)` | - | 0.079 ± 0.000 | 0.079 ± 0.000 | 0.272 ± 0.001 | 0.245 ± 0.005 | - | - |
| batched | `batched_eigh` | f64 | 4 | `16x16xbatch256 (native batch layout)` | - | 1.182 ± 0.001 | 1.184 ± 0.001 | 4.536 ± 0.007 | 2.639 ± 0.333 | - | - |
| batched | `batched_eigh` | f64 | 4 | `16x16xbatch64 (native batch layout)` | - | 0.298 ± 0.000 | 0.299 ± 0.001 | 1.118 ± 0.001 | 0.458 ± 0.009 | - | - |
| batched | `batched_eigh` | f64 | 4 | `2x2xbatch1024 (native batch layout)` | - | 0.392 ± 0.001 | 0.391 ± 0.001 | 0.333 ± 0.001 | 0.289 ± 0.001 | - | - |
| batched | `batched_eigh` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.010 ± 0.000 | 0.009 ± 0.000 | 0.011 ± 0.000 | 0.012 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 4 | `2x2xbatch256 (native batch layout)` | - | 0.102 ± 0.000 | 0.100 ± 0.000 | 0.088 ± 0.000 | 0.076 ± 0.001 | - | - |
| batched | `batched_eigh` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.029 ± 0.000 | 0.028 ± 0.000 | 0.026 ± 0.001 | 0.021 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 4 | `4x4xbatch1024 (native batch layout)` | - | 0.458 ± 0.001 | 0.458 ± 0.000 | 1.732 ± 0.002 | 1.148 ± 0.008 | - | - |
| batched | `batched_eigh` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.031 ± 0.000 | 0.031 ± 0.000 | 0.033 ± 0.000 | 0.035 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 4 | `4x4xbatch256 (native batch layout)` | - | 0.447 ± 0.000 | 0.447 ± 0.000 | 0.437 ± 0.000 | 0.446 ± 0.002 | - | - |
| batched | `batched_eigh` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.115 ± 0.000 | 0.114 ± 0.000 | 0.113 ± 0.000 | 0.114 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 4 | `8x8xbatch1024 (native batch layout)` | - | 1.320 ± 0.001 | 1.316 ± 0.001 | 5.248 ± 0.006 | 2.466 ± 0.445 | - | - |
| batched | `batched_eigh` | f64 | 4 | `8x8xbatch16 (native batch layout)` | - | 0.083 ± 0.001 | 0.082 ± 0.000 | 0.087 ± 0.000 | 0.097 ± 0.002 | - | - |
| batched | `batched_eigh` | f64 | 4 | `8x8xbatch256 (native batch layout)` | - | 0.336 ± 0.000 | 0.336 ± 0.000 | 1.317 ± 0.001 | 0.554 ± 0.011 | - | - |
| batched | `batched_eigh` | f64 | 4 | `8x8xbatch64 (native batch layout)` | - | 0.090 ± 0.000 | 0.088 ± 0.000 | 0.332 ± 0.000 | 0.373 ± 0.000 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `16x16xbatch1024 (native batch layout)` | - | 0.067 ± 0.001 | 0.070 ± 0.001 | 0.199 ± 0.003 | 0.802 ± 0.007 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `16x16xbatch16 (native batch layout)` | - | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.014 ± 0.000 | 0.097 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `16x16xbatch256 (native batch layout)` | - | 0.021 ± 0.000 | 0.022 ± 0.000 | 0.055 ± 0.000 | 0.164 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `16x16xbatch64 (native batch layout)` | - | 0.009 ± 0.000 | 0.010 ± 0.000 | 0.022 ± 0.000 | 0.101 ± 0.000 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `2x2xbatch1024 (native batch layout)` | - | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.029 ± 0.000 | 0.097 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.010 ± 0.000 | 0.095 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `2x2xbatch256 (native batch layout)` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.014 ± 0.000 | 0.097 ± 0.000 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.011 ± 0.000 | 0.096 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `4x4xbatch1024 (native batch layout)` | - | 0.011 ± 0.000 | 0.011 ± 0.000 | 0.043 ± 0.000 | 0.180 ± 0.003 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.011 ± 0.000 | 0.097 ± 0.000 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `4x4xbatch256 (native batch layout)` | - | 0.007 ± 0.000 | 0.007 ± 0.000 | 0.034 ± 0.000 | 0.097 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.016 ± 0.000 | 0.096 ± 0.000 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `8x8xbatch1024 (native batch layout)` | - | 0.034 ± 0.000 | 0.034 ± 0.000 | 0.051 ± 0.000 | 0.287 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `8x8xbatch16 (native batch layout)` | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.011 ± 0.000 | 0.096 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `8x8xbatch256 (native batch layout)` | - | 0.013 ± 0.000 | 0.013 ± 0.000 | 0.021 ± 0.000 | 0.103 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `8x8xbatch64 (native batch layout)` | - | 0.007 ± 0.000 | 0.008 ± 0.000 | 0.014 ± 0.000 | 0.097 ± 0.001 | - | - |
| batched | `batched_qr` | f64 | 4 | `16x16xbatch1024 (native batch layout)` | - | 1.118 ± 0.004 | 1.128 ± 0.007 | 3.669 ± 0.015 | 2.161 ± 0.049 | - | - |
| batched | `batched_qr` | f64 | 4 | `16x16xbatch16 (native batch layout)` | - | 0.025 ± 0.000 | 0.024 ± 0.000 | 0.064 ± 0.000 | 0.091 ± 0.001 | - | - |
| batched | `batched_qr` | f64 | 4 | `16x16xbatch256 (native batch layout)` | - | 0.284 ± 0.001 | 0.285 ± 0.001 | 0.939 ± 0.005 | 0.709 ± 0.053 | - | - |
| batched | `batched_qr` | f64 | 4 | `16x16xbatch64 (native batch layout)` | - | 0.077 ± 0.000 | 0.077 ± 0.000 | 0.243 ± 0.001 | 0.242 ± 0.003 | - | - |
| batched | `batched_qr` | f64 | 4 | `2x2xbatch1024 (native batch layout)` | - | 0.237 ± 0.004 | 0.234 ± 0.000 | 0.138 ± 0.000 | 0.220 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.008 ± 0.000 | 0.007 ± 0.000 | 0.007 ± 0.000 | 0.011 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 4 | `2x2xbatch256 (native batch layout)` | - | 0.062 ± 0.001 | 0.061 ± 0.000 | 0.038 ± 0.000 | 0.058 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.019 ± 0.001 | 0.018 ± 0.000 | 0.013 ± 0.000 | 0.021 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 4 | `4x4xbatch1024 (native batch layout)` | - | 0.146 ± 0.000 | 0.145 ± 0.001 | 0.415 ± 0.001 | 0.641 ± 0.001 | - | - |
| batched | `batched_qr` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.013 ± 0.000 | 0.012 ± 0.000 | 0.011 ± 0.000 | 0.017 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 4 | `4x4xbatch256 (native batch layout)` | - | 0.138 ± 0.000 | 0.136 ± 0.000 | 0.108 ± 0.000 | 0.166 ± 0.001 | - | - |
| batched | `batched_qr` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.038 ± 0.000 | 0.037 ± 0.000 | 0.031 ± 0.000 | 0.045 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 4 | `8x8xbatch1024 (native batch layout)` | - | 0.406 ± 0.001 | 0.405 ± 0.001 | 1.074 ± 0.002 | 0.815 ± 0.052 | - | - |
| batched | `batched_qr` | f64 | 4 | `8x8xbatch16 (native batch layout)` | - | 0.028 ± 0.000 | 0.027 ± 0.000 | 0.022 ± 0.000 | 0.033 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 4 | `8x8xbatch256 (native batch layout)` | - | 0.107 ± 0.000 | 0.103 ± 0.000 | 0.281 ± 0.001 | 0.455 ± 0.001 | - | - |
| batched | `batched_qr` | f64 | 4 | `8x8xbatch64 (native batch layout)` | - | 0.098 ± 0.002 | 0.098 ± 0.000 | 0.074 ± 0.000 | 0.117 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 4 | `16x16xbatch1024 (native batch layout),rhs=1` | - | 0.418 ± 0.004 | 0.442 ± 0.004 | 0.587 ± 0.002 | 1.373 ± 0.256 | - | - |
| batched | `batched_solve` | f64 | 4 | `16x16xbatch16 (native batch layout),rhs=1` | - | 0.030 ± 0.000 | 0.027 ± 0.000 | 0.024 ± 0.000 | 0.039 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 4 | `16x16xbatch256 (native batch layout),rhs=1` | - | 0.112 ± 0.001 | 0.112 ± 0.000 | 0.165 ± 0.000 | 0.371 ± 0.009 | - | - |
| batched | `batched_solve` | f64 | 4 | `16x16xbatch64 (native batch layout),rhs=1` | - | 0.035 ± 0.000 | 0.034 ± 0.000 | 0.055 ± 0.001 | 0.132 ± 0.002 | - | - |
| batched | `batched_solve` | f64 | 4 | `2x2xbatch1024 (native batch layout),rhs=1` | - | 0.149 ± 0.000 | 0.113 ± 0.000 | 0.056 ± 0.000 | 0.221 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 4 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.007 ± 0.000 | 0.006 ± 0.000 | 0.014 ± 0.000 | 0.010 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 4 | `2x2xbatch256 (native batch layout),rhs=1` | - | 0.041 ± 0.000 | 0.031 ± 0.000 | 0.025 ± 0.000 | 0.060 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 4 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.014 ± 0.000 | 0.011 ± 0.000 | 0.016 ± 0.000 | 0.016 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 4 | `4x4xbatch1024 (native batch layout),rhs=1` | - | 0.064 ± 0.000 | 0.078 ± 0.002 | 0.079 ± 0.000 | 0.320 ± 0.001 | - | - |
| batched | `batched_solve` | f64 | 4 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.008 ± 0.000 | 0.007 ± 0.000 | 0.015 ± 0.000 | 0.013 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 4 | `4x4xbatch256 (native batch layout),rhs=1` | - | 0.058 ± 0.000 | 0.049 ± 0.000 | 0.030 ± 0.000 | 0.085 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 4 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.018 ± 0.000 | 0.015 ± 0.000 | 0.018 ± 0.000 | 0.026 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 4 | `8x8xbatch1024 (native batch layout),rhs=1` | - | 0.151 ± 0.001 | 0.161 ± 0.001 | 0.225 ± 0.001 | 0.614 ± 0.010 | - | - |
| batched | `batched_solve` | f64 | 4 | `8x8xbatch16 (native batch layout),rhs=1` | - | 0.014 ± 0.000 | 0.012 ± 0.000 | 0.017 ± 0.000 | 0.014 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 4 | `8x8xbatch256 (native batch layout),rhs=1` | - | 0.045 ± 0.000 | 0.045 ± 0.000 | 0.071 ± 0.000 | 0.169 ± 0.002 | - | - |
| batched | `batched_solve` | f64 | 4 | `8x8xbatch64 (native batch layout),rhs=1` | - | 0.040 ± 0.000 | 0.036 ± 0.000 | 0.028 ± 0.000 | 0.048 ± 0.001 | - | - |
| batched | `batched_svd` | f64 | 4 | `16x16xbatch1024 (native batch layout)` | - | 8.257 ± 0.009 | 8.251 ± 0.005 | 39.795 ± 0.040 | 10.285 ± 9.788 | - | - |
| batched | `batched_svd` | f64 | 4 | `16x16xbatch16 (native batch layout)` | - | 0.134 ± 0.000 | 0.133 ± 0.000 | 0.613 ± 0.001 | 0.238 ± 0.004 | - | - |
| batched | `batched_svd` | f64 | 4 | `16x16xbatch256 (native batch layout)` | - | 2.066 ± 0.001 | 2.076 ± 0.001 | 10.029 ± 0.026 | 5.071 ± 0.051 | - | - |
| batched | `batched_svd` | f64 | 4 | `16x16xbatch64 (native batch layout)` | - | 0.518 ± 0.000 | 0.521 ± 0.001 | 2.483 ± 0.003 | 0.719 ± 0.007 | - | - |
| batched | `batched_svd` | f64 | 4 | `2x2xbatch1024 (native batch layout)` | - | 0.907 ± 0.001 | 0.906 ± 0.001 | 0.893 ± 0.002 | 1.046 ± 0.008 | - | - |
| batched | `batched_svd` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.019 ± 0.000 | 0.018 ± 0.000 | 0.020 ± 0.000 | 0.025 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 4 | `2x2xbatch256 (native batch layout)` | - | 0.230 ± 0.000 | 0.230 ± 0.000 | 0.229 ± 0.000 | 0.263 ± 0.001 | - | - |
| batched | `batched_svd` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.061 ± 0.000 | 0.060 ± 0.000 | 0.062 ± 0.000 | 0.074 ± 0.001 | - | - |
| batched | `batched_svd` | f64 | 4 | `4x4xbatch1024 (native batch layout)` | - | 0.751 ± 0.001 | 0.754 ± 0.000 | 3.582 ± 0.004 | 1.102 ± 0.005 | - | - |
| batched | `batched_svd` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.049 ± 0.000 | 0.048 ± 0.000 | 0.062 ± 0.000 | 0.061 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 4 | `4x4xbatch256 (native batch layout)` | - | 0.733 ± 0.001 | 0.732 ± 0.000 | 0.902 ± 0.001 | 0.859 ± 0.001 | - | - |
| batched | `batched_svd` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.189 ± 0.000 | 0.186 ± 0.000 | 0.229 ± 0.000 | 0.215 ± 0.001 | - | - |
| batched | `batched_svd` | f64 | 4 | `8x8xbatch1024 (native batch layout)` | - | 2.285 ± 0.003 | 2.282 ± 0.004 | 12.210 ± 0.008 | 5.440 ± 2.566 | - | - |
| batched | `batched_svd` | f64 | 4 | `8x8xbatch16 (native batch layout)` | - | 0.144 ± 0.000 | 0.142 ± 0.000 | 0.195 ± 0.000 | 0.172 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 4 | `8x8xbatch256 (native batch layout)` | - | 0.576 ± 0.001 | 0.580 ± 0.000 | 3.061 ± 0.004 | 0.752 ± 0.005 | - | - |
| batched | `batched_svd` | f64 | 4 | `8x8xbatch64 (native batch layout)` | - | 0.150 ± 0.000 | 0.150 ± 0.000 | 0.768 ± 0.001 | 0.467 ± 0.015 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `16x16xbatch1024 (native batch layout)` | - | 0.344 ± 0.002 | 0.243 ± 0.001 | 6.137 ± 0.042 | 1.933 ± 0.066 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `16x16xbatch16 (native batch layout)` | - | 0.035 ± 0.000 | 0.023 ± 0.000 | 0.169 ± 0.001 | 0.033 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `16x16xbatch256 (native batch layout)` | - | 0.112 ± 0.001 | 0.078 ± 0.000 | 1.625 ± 0.006 | 0.495 ± 0.009 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `16x16xbatch64 (native batch layout)` | - | 0.054 ± 0.001 | 0.035 ± 0.000 | 0.456 ± 0.003 | 0.124 ± 0.002 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `2x2xbatch1024 (native batch layout)` | - | 0.025 ± 0.001 | 0.014 ± 0.000 | 0.126 ± 0.000 | 0.016 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.018 ± 0.000 | 0.009 ± 0.000 | 0.068 ± 0.000 | 0.008 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `2x2xbatch256 (native batch layout)` | - | 0.020 ± 0.000 | 0.010 ± 0.000 | 0.083 ± 0.001 | 0.014 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.019 ± 0.000 | 0.009 ± 0.000 | 0.071 ± 0.000 | 0.010 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `4x4xbatch1024 (native batch layout)` | - | 0.059 ± 0.000 | 0.039 ± 0.000 | 0.172 ± 0.001 | 0.531 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.020 ± 0.000 | 0.010 ± 0.000 | 0.072 ± 0.000 | 0.013 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `4x4xbatch256 (native batch layout)` | - | 0.035 ± 0.000 | 0.025 ± 0.000 | 0.143 ± 0.001 | 0.136 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.023 ± 0.001 | 0.013 ± 0.000 | 0.087 ± 0.000 | 0.037 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `8x8xbatch1024 (native batch layout)` | - | 0.153 ± 0.001 | 0.117 ± 0.000 | 4.595 ± 0.011 | 0.864 ± 0.006 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `8x8xbatch16 (native batch layout)` | - | 0.024 ± 0.000 | 0.015 ± 0.000 | 0.143 ± 0.000 | 0.016 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `8x8xbatch256 (native batch layout)` | - | 0.065 ± 0.001 | 0.045 ± 0.000 | 1.228 ± 0.007 | 0.212 ± 0.002 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `8x8xbatch64 (native batch layout)` | - | 0.038 ± 0.000 | 0.026 ± 0.000 | 0.358 ± 0.002 | 0.057 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `16x16xbatch1024 (native batch layout),rhs=1` | - | 0.714 ± 0.002 | 1.746 ± 0.009 | 1.130 ± 0.015 | 2.486 ± 0.260 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `16x16xbatch16 (native batch layout),rhs=1` | - | 0.061 ± 0.001 | 0.111 ± 0.000 | 0.082 ± 0.000 | 0.063 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `16x16xbatch256 (native batch layout),rhs=1` | - | 0.207 ± 0.002 | 0.468 ± 0.001 | 0.374 ± 0.001 | 0.691 ± 0.013 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `16x16xbatch64 (native batch layout),rhs=1` | - | 0.099 ± 0.001 | 0.193 ± 0.001 | 0.172 ± 0.001 | 0.217 ± 0.008 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `2x2xbatch1024 (native batch layout),rhs=1` | - | 0.274 ± 0.002 | 0.525 ± 0.000 | 0.136 ± 0.000 | 0.454 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.029 ± 0.001 | 0.030 ± 0.000 | 0.051 ± 0.000 | 0.018 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `2x2xbatch256 (native batch layout),rhs=1` | - | 0.088 ± 0.001 | 0.148 ± 0.000 | 0.072 ± 0.000 | 0.119 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.041 ± 0.000 | 0.054 ± 0.000 | 0.055 ± 0.000 | 0.036 ± 0.002 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `4x4xbatch1024 (native batch layout),rhs=1` | - | 0.247 ± 0.001 | 0.454 ± 0.011 | 0.216 ± 0.001 | 0.654 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.031 ± 0.000 | 0.034 ± 0.000 | 0.053 ± 0.000 | 0.016 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `4x4xbatch256 (native batch layout),rhs=1` | - | 0.108 ± 0.001 | 0.208 ± 0.000 | 0.092 ± 0.001 | 0.170 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.046 ± 0.000 | 0.069 ± 0.000 | 0.061 ± 0.000 | 0.049 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `8x8xbatch1024 (native batch layout),rhs=1` | - | 0.293 ± 0.004 | 0.665 ± 0.002 | 0.556 ± 0.001 | 1.135 ± 0.041 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `8x8xbatch16 (native batch layout),rhs=1` | - | 0.039 ± 0.001 | 0.054 ± 0.000 | 0.060 ± 0.000 | 0.027 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `8x8xbatch256 (native batch layout),rhs=1` | - | 0.145 ± 0.001 | 0.264 ± 0.001 | 0.224 ± 0.001 | 0.305 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `8x8xbatch64 (native batch layout),rhs=1` | - | 0.078 ± 0.001 | 0.148 ± 0.000 | 0.094 ± 0.000 | 0.086 ± 0.001 | - | - |
| large | `eigh` | f64 | 4 | `1024x1024` | - | 31.357 ± 0.039 | 32.206 ± 0.050 | 84.721 ± 0.716 | 99.947 ± 2.961 | - | - |
| large | `eigh` | f64 | 4 | `128x128` | - | 1.165 ± 0.001 | 1.146 ± 0.007 | 0.717 ± 0.003 | 1.165 ± 0.002 | - | - |
| large | `eigh` | f64 | 4 | `256x256` | - | 3.892 ± 0.010 | 3.657 ± 0.235 | 3.105 ± 0.009 | 4.720 ± 0.045 | - | - |
| large | `eigh` | f64 | 4 | `512x512` | - | 5.937 ± 0.018 | 5.610 ± 0.019 | 13.983 ± 0.048 | 23.923 ± 0.662 | - | - |
| large | `eigh` | f64 | 4 | `64x64` | - | 0.256 ± 0.001 | 0.253 ± 0.001 | 0.192 ± 0.000 | 0.293 ± 0.000 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `1024x1024` | - | 84.568 ± 0.223 | 72.526 ± 0.070 | 143.310 ± 1.042 | 125.788 ± 3.283 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `256x256` | - | 8.508 ± 0.039 | 6.045 ± 0.243 | 4.057 ± 0.016 | 5.663 ± 0.126 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `512x512` | - | 13.749 ± 0.054 | 14.264 ± 0.023 | 22.377 ± 0.084 | 26.181 ± 0.282 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `1024x1024` | - | 48.382 ± 0.189 | 72.049 ± 0.592 | 99.656 ± 0.127 | 125.857 ± 4.028 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `256x256` | - | 4.398 ± 0.113 | 6.380 ± 0.059 | 3.468 ± 0.012 | 5.682 ± 0.108 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `512x512` | - | 7.757 ± 0.025 | 14.262 ± 0.027 | 17.967 ± 0.445 | 26.674 ± 0.197 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 4 | `1024x1024` | - | 80.676 ± 0.106 | 43.796 ± 0.065 | 181.677 ± 2.250 | 62.539 ± 0.848 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 4 | `256x256` | - | 2.279 ± 0.010 | 1.497 ± 0.004 | 3.674 ± 0.049 | 1.450 ± 0.019 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 4 | `512x512` | - | 12.225 ± 0.040 | 7.252 ± 0.024 | 29.660 ± 0.191 | 9.445 ± 0.344 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 4 | `1024x1024` | - | 80.405 ± 1.586 | 48.672 ± 0.050 | 82.760 ± 1.814 | 61.262 ± 1.111 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 4 | `256x256` | - | 1.965 ± 0.005 | 1.569 ± 0.006 | 1.814 ± 0.013 | 1.340 ± 0.040 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 4 | `512x512` | - | 11.236 ± 0.019 | 8.163 ± 0.037 | 12.514 ± 0.040 | 9.116 ± 0.075 | - | - |
| large | `grad_sum_matmul` | f64 | 4 | `1024x1024` | - | 6.270 ± 0.009 | 6.278 ± 0.013 | 19.183 ± 0.036 | 13.442 ± 0.051 | - | - |
| large | `grad_sum_matmul` | f64 | 4 | `128x128` | - | 0.023 ± 0.000 | 0.023 ± 0.000 | 0.051 ± 0.000 | 0.070 ± 0.016 | - | - |
| large | `grad_sum_matmul` | f64 | 4 | `256x256` | - | 0.114 ± 0.000 | 0.113 ± 0.001 | 0.273 ± 0.002 | 0.295 ± 0.008 | - | - |
| large | `grad_sum_matmul` | f64 | 4 | `512x512` | - | 0.807 ± 0.005 | 0.809 ± 0.003 | 3.200 ± 0.010 | 1.979 ± 0.180 | - | - |
| large | `grad_sum_matmul` | f64 | 4 | `64x64` | - | 0.009 ± 0.000 | 0.009 ± 0.000 | 0.016 ± 0.000 | 0.021 ± 0.004 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 4 | `1024x1024` | - | 22.469 ± 0.055 | 21.466 ± 0.022 | 52.628 ± 6.330 | 40.226 ± 0.370 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 4 | `128x128` | - | 0.088 ± 0.001 | 0.066 ± 0.000 | 0.174 ± 0.001 | 0.148 ± 0.004 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 4 | `256x256` | - | 0.400 ± 0.002 | 0.346 ± 0.001 | 0.842 ± 0.005 | 0.744 ± 0.011 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 4 | `512x512` | - | 2.780 ± 0.008 | 2.650 ± 0.016 | 8.103 ± 0.024 | 6.029 ± 0.680 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 4 | `64x64` | - | 0.038 ± 0.000 | 0.026 ± 0.000 | 0.063 ± 0.000 | 0.052 ± 0.001 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 4 | `1024x1024` | - | 128.134 ± 0.519 | 72.336 ± 0.072 | 118.629 ± 0.643 | 104.816 ± 0.976 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 4 | `256x256` | - | 3.153 ± 0.023 | 2.334 ± 0.004 | 2.816 ± 0.013 | 2.944 ± 0.084 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 4 | `512x512` | - | 19.124 ± 0.244 | 12.676 ± 0.035 | 20.078 ± 0.064 | 17.728 ± 0.598 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 4 | `1024x1024` | - | 100.221 ± 0.302 | 72.487 ± 0.132 | 119.740 ± 0.433 | 104.378 ± 0.449 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 4 | `256x256` | - | 2.335 ± 0.007 | 2.312 ± 0.014 | 3.038 ± 0.032 | 3.069 ± 0.061 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 4 | `512x512` | - | 14.893 ± 0.045 | 12.423 ± 0.025 | 22.421 ± 0.155 | 18.538 ± 0.166 | - | - |
| large | `grad_sum_solve_backward` | f64 | 4 | `1024x1024,rhs=1` | - | 4.212 ± 0.022 | 12.140 ± 0.026 | 9.363 ± 0.065 | 8.460 ± 0.785 | - | - |
| large | `grad_sum_solve_backward` | f64 | 4 | `128x128,rhs=1` | - | 0.099 ± 0.001 | 0.206 ± 0.001 | 0.170 ± 0.001 | 0.127 ± 0.002 | - | - |
| large | `grad_sum_solve_backward` | f64 | 4 | `256x256,rhs=1` | - | 0.246 ± 0.004 | 0.657 ± 0.003 | 0.349 ± 0.002 | 0.446 ± 0.014 | - | - |
| large | `grad_sum_solve_backward` | f64 | 4 | `512x512,rhs=1` | - | 0.853 ± 0.156 | 2.485 ± 0.007 | 1.921 ± 0.027 | 2.649 ± 0.280 | - | - |
| large | `grad_sum_solve_backward` | f64 | 4 | `64x64,rhs=1` | - | 0.053 ± 0.002 | 0.086 ± 0.001 | 0.074 ± 0.000 | 0.041 ± 0.001 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 4 | `1024x1024,rhs=1` | - | 8.610 ± 0.025 | 8.069 ± 0.021 | 8.922 ± 0.038 | 7.713 ± 0.045 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 4 | `256x256,rhs=1` | - | 0.472 ± 0.002 | 0.428 ± 0.001 | 0.514 ± 0.016 | 0.367 ± 0.007 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 4 | `512x512,rhs=1` | - | 1.761 ± 0.047 | 1.653 ± 0.014 | 1.930 ± 0.025 | 1.776 ± 0.017 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 4 | `1024x1024,rhs=1` | - | 4.094 ± 0.017 | 7.767 ± 0.011 | 14.847 ± 0.039 | 7.464 ± 0.040 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 4 | `256x256,rhs=1` | - | 0.253 ± 0.001 | 0.429 ± 0.000 | 0.579 ± 0.015 | 0.377 ± 0.011 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 4 | `512x512,rhs=1` | - | 0.919 ± 0.007 | 1.635 ± 0.021 | 2.878 ± 0.009 | 1.791 ± 0.047 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 4 | `1024x1024` | - | 149.664 ± 0.549 | 224.747 ± 1.428 | 296.460 ± 1.258 | 345.063 ± 7.020 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 4 | `128x128` | - | 1.887 ± 0.008 | 2.746 ± 0.004 | 2.169 ± 0.007 | 2.233 ± 0.020 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 4 | `256x256` | - | 9.158 ± 0.017 | 13.873 ± 0.022 | 10.122 ± 0.024 | 10.392 ± 0.088 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 4 | `512x512` | - | 26.148 ± 0.038 | 41.000 ± 0.053 | 64.224 ± 0.327 | 73.615 ± 0.432 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 4 | `64x64` | - | 0.502 ± 0.003 | 0.694 ± 0.001 | 0.533 ± 0.002 | 0.500 ± 0.003 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `1024x1024` | - | 294.976 ± 0.642 | 209.796 ± 1.893 | 323.044 ± 1.520 | 342.477 ± 1.444 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `256x256` | - | 18.012 ± 0.081 | 13.855 ± 0.037 | 10.987 ± 0.036 | 10.291 ± 0.093 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `512x512` | - | 51.630 ± 0.363 | 41.148 ± 0.036 | 63.662 ± 1.019 | 73.314 ± 0.756 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `1024x1024` | - | 149.807 ± 0.149 | 224.291 ± 1.277 | 275.076 ± 2.819 | 347.292 ± 6.865 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `256x256` | - | 9.158 ± 0.033 | 13.850 ± 0.030 | 10.219 ± 0.021 | 10.930 ± 0.133 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `512x512` | - | 26.174 ± 0.029 | 41.116 ± 0.099 | 65.086 ± 1.435 | 73.146 ± 0.661 | - | - |
| large | `matmul` | f64 | 4 | `1024x1024` | - | 6.233 ± 0.003 | 6.237 ± 0.015 | 17.751 ± 0.152 | 13.159 ± 0.461 | - | - |
| large | `matmul` | f64 | 4 | `128x128` | - | 0.020 ± 0.000 | 0.019 ± 0.000 | 0.055 ± 0.000 | 0.065 ± 0.018 | - | - |
| large | `matmul` | f64 | 4 | `256x256` | - | 0.104 ± 0.002 | 0.105 ± 0.000 | 0.285 ± 0.004 | 0.271 ± 0.035 | - | - |
| large | `matmul` | f64 | 4 | `512x512` | - | 0.791 ± 0.003 | 0.793 ± 0.004 | 3.063 ± 0.011 | 1.739 ± 0.015 | - | - |
| large | `matmul_rect` | f64 | 4 | `1024x256 * 256x1024` | - | 1.573 ± 0.008 | 1.569 ± 0.005 | 4.403 ± 0.007 | 3.346 ± 0.124 | - | - |
| large | `matmul_rect` | f64 | 4 | `256x1024 * 1024x256` | - | 0.390 ± 0.002 | 0.393 ± 0.003 | 0.989 ± 0.007 | 0.971 ± 0.034 | - | - |
| large | `qr` | f64 | 4 | `1024x1024` | - | 18.691 ± 0.048 | 18.712 ± 0.060 | 45.601 ± 0.072 | 51.002 ± 0.212 | - | - |
| large | `qr` | f64 | 4 | `128x128` | - | 0.271 ± 0.000 | 0.270 ± 0.001 | 0.324 ± 0.001 | 0.536 ± 0.002 | - | - |
| large | `qr` | f64 | 4 | `256x256` | - | 0.790 ± 0.006 | 0.779 ± 0.003 | 1.418 ± 0.005 | 1.873 ± 0.015 | - | - |
| large | `qr` | f64 | 4 | `512x512` | - | 3.581 ± 0.024 | 3.578 ± 0.009 | 9.676 ± 0.020 | 11.069 ± 0.035 | - | - |
| large | `qr` | f64 | 4 | `64x64` | - | 0.061 ± 0.000 | 0.059 ± 0.000 | 0.093 ± 0.000 | 0.077 ± 0.002 | - | - |
| large | `solve` | f64 | 4 | `1024x1024,rhs=1` | - | 4.069 ± 0.007 | 3.829 ± 0.005 | 8.320 ± 0.045 | 7.720 ± 0.357 | - | - |
| large | `solve` | f64 | 4 | `1024x1024,rhs=16` | - | 4.346 ± 0.009 | 4.010 ± 0.002 | 9.395 ± 0.032 | 7.951 ± 0.580 | - | - |
| large | `solve` | f64 | 4 | `1024x1024,rhs=64` | - | 5.294 ± 0.007 | 4.712 ± 0.012 | 10.317 ± 0.034 | 8.814 ± 1.520 | - | - |
| large | `solve` | f64 | 4 | `128x128,rhs=1` | - | 0.067 ± 0.000 | 0.058 ± 0.000 | 0.116 ± 0.000 | 0.106 ± 0.000 | - | - |
| large | `solve` | f64 | 4 | `128x128,rhs=16` | - | 0.084 ± 0.001 | 0.067 ± 0.001 | 0.137 ± 0.003 | 0.161 ± 0.006 | - | - |
| large | `solve` | f64 | 4 | `128x128,rhs=64` | - | 0.132 ± 0.001 | 0.094 ± 0.001 | 0.169 ± 0.002 | 0.201 ± 0.030 | - | - |
| large | `solve` | f64 | 4 | `256x256,rhs=1` | - | 0.217 ± 0.001 | 0.192 ± 0.001 | 0.266 ± 0.004 | 0.392 ± 0.108 | - | - |
| large | `solve` | f64 | 4 | `256x256,rhs=16` | - | 0.256 ± 0.002 | 0.212 ± 0.001 | 0.318 ± 0.003 | 0.485 ± 0.047 | - | - |
| large | `solve` | f64 | 4 | `256x256,rhs=64` | - | 0.392 ± 0.003 | 0.286 ± 0.009 | 0.414 ± 0.003 | 0.596 ± 0.057 | - | - |
| large | `solve` | f64 | 4 | `512x512,rhs=1` | - | 0.890 ± 0.004 | 0.809 ± 0.002 | 1.645 ± 0.006 | 2.501 ± 0.018 | - | - |
| large | `solve` | f64 | 4 | `512x512,rhs=16` | - | 1.015 ± 0.004 | 0.877 ± 0.007 | 1.888 ± 0.016 | 2.101 ± 0.445 | - | - |
| large | `solve` | f64 | 4 | `512x512,rhs=64` | - | 1.425 ± 0.003 | 1.162 ± 0.003 | 2.216 ± 0.015 | 2.589 ± 0.473 | - | - |
| large | `solve` | f64 | 4 | `64x64,rhs=1` | - | 0.025 ± 0.000 | 0.023 ± 0.000 | 0.035 ± 0.000 | 0.031 ± 0.000 | - | - |
| large | `solve` | f64 | 4 | `64x64,rhs=16` | - | 0.031 ± 0.000 | 0.025 ± 0.000 | 0.044 ± 0.001 | 0.048 ± 0.003 | - | - |
| large | `solve` | f64 | 4 | `64x64,rhs=64` | - | 0.056 ± 0.000 | 0.036 ± 0.000 | 0.056 ± 0.001 | 0.117 ± 0.002 | - | - |
| large | `svd` | f64 | 4 | `1024x1024` | - | 137.343 ± 0.486 | 126.636 ± 0.159 | 237.219 ± 3.028 | 300.720 ± 3.179 | - | - |
| large | `svd` | f64 | 4 | `128x128` | - | 1.822 ± 0.003 | 1.816 ± 0.002 | 1.930 ± 0.003 | 2.087 ± 0.100 | - | - |
| large | `svd` | f64 | 4 | `256x256` | - | 8.780 ± 0.014 | 8.824 ± 0.030 | 9.407 ± 0.020 | 9.712 ± 0.059 | - | - |
| large | `svd` | f64 | 4 | `512x512` | - | 24.478 ± 0.034 | 24.454 ± 0.036 | 47.394 ± 0.046 | 66.148 ± 0.820 | - | - |
| large | `svd` | f64 | 4 | `64x64` | - | 0.459 ± 0.001 | 0.460 ± 0.001 | 0.471 ± 0.001 | 0.465 ± 0.004 | - | - |
| small | `eigh` | f64 | 4 | `16x16` | - | 0.021 ± 0.000 | 0.020 ± 0.000 | 0.022 ± 0.000 | 0.030 ± 0.000 | - | - |
| small | `eigh` | f64 | 4 | `2x2` | - | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `eigh` | f64 | 4 | `32x32` | - | 0.070 ± 0.000 | 0.069 ± 0.000 | 0.073 ± 0.000 | 0.083 ± 0.001 | - | - |
| small | `eigh` | f64 | 4 | `4x4` | - | 0.006 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `eigh` | f64 | 4 | `8x8` | - | 0.009 ± 0.000 | 0.008 ± 0.000 | 0.010 ± 0.000 | 0.013 ± 0.000 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 4 | `16x16` | - | 0.002 ± 0.000 | 0.006 ± 0.000 | 0.010 ± 0.000 | 0.095 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 4 | `2x2` | - | 0.002 ± 0.000 | 0.005 ± 0.000 | 0.009 ± 0.000 | 0.092 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 4 | `32x32` | - | 0.006 ± 0.000 | 0.010 ± 0.000 | 0.013 ± 0.000 | 0.097 ± 0.002 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 4 | `4x4` | - | 0.002 ± 0.000 | 0.006 ± 0.000 | 0.009 ± 0.000 | 0.093 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 4 | `8x8` | - | 0.002 ± 0.000 | 0.006 ± 0.000 | 0.010 ± 0.000 | 0.095 ± 0.001 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `16x16` | - | 0.065 ± 0.000 | 0.046 ± 0.000 | 0.103 ± 0.002 | 0.028 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `2x2` | - | 0.029 ± 0.000 | 0.018 ± 0.000 | 0.080 ± 0.001 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `32x32` | - | 0.180 ± 0.003 | 0.130 ± 0.001 | 0.169 ± 0.002 | 0.087 ± 0.001 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `4x4` | - | 0.032 ± 0.000 | 0.020 ± 0.000 | 0.082 ± 0.002 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `8x8` | - | 0.039 ± 0.000 | 0.026 ± 0.000 | 0.086 ± 0.002 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `16x16` | - | 0.043 ± 0.000 | 0.044 ± 0.000 | 0.087 ± 0.001 | 0.029 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `2x2` | - | 0.024 ± 0.000 | 0.016 ± 0.000 | 0.067 ± 0.000 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `32x32` | - | 0.106 ± 0.003 | 0.128 ± 0.001 | 0.147 ± 0.000 | 0.089 ± 0.001 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `4x4` | - | 0.026 ± 0.000 | 0.019 ± 0.000 | 0.071 ± 0.000 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `8x8` | - | 0.030 ± 0.000 | 0.024 ± 0.000 | 0.073 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 4 | `16x16` | - | 0.081 ± 0.000 | 0.030 ± 0.000 | 0.146 ± 0.002 | 0.014 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 4 | `2x2` | - | 0.070 ± 0.000 | 0.023 ± 0.000 | 0.134 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 4 | `32x32` | - | 0.135 ± 0.001 | 0.057 ± 0.000 | 0.182 ± 0.003 | 0.023 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 4 | `4x4` | - | 0.072 ± 0.000 | 0.024 ± 0.000 | 0.132 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 4 | `8x8` | - | 0.075 ± 0.000 | 0.026 ± 0.000 | 0.134 ± 0.002 | 0.015 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 4 | `16x16` | - | 0.070 ± 0.000 | 0.029 ± 0.000 | 0.116 ± 0.001 | 0.013 ± 0.001 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 4 | `2x2` | - | 0.061 ± 0.000 | 0.022 ± 0.000 | 0.107 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 4 | `32x32` | - | 0.119 ± 0.001 | 0.056 ± 0.001 | 0.141 ± 0.001 | 0.022 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 4 | `4x4` | - | 0.062 ± 0.000 | 0.022 ± 0.000 | 0.108 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 4 | `8x8` | - | 0.065 ± 0.000 | 0.024 ± 0.000 | 0.108 ± 0.001 | 0.014 ± 0.000 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 4 | `16x16` | - | 0.019 ± 0.000 | 0.009 ± 0.000 | 0.031 ± 0.000 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 4 | `2x2` | - | 0.017 ± 0.000 | 0.008 ± 0.000 | 0.027 ± 0.000 | 0.009 ± 0.001 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 4 | `32x32` | - | 0.031 ± 0.000 | 0.021 ± 0.000 | 0.040 ± 0.000 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 4 | `4x4` | - | 0.018 ± 0.000 | 0.008 ± 0.000 | 0.029 ± 0.000 | 0.009 ± 0.001 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 4 | `8x8` | - | 0.018 ± 0.000 | 0.009 ± 0.000 | 0.028 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 4 | `16x16` | - | 0.081 ± 0.000 | 0.041 ± 0.000 | 0.105 ± 0.002 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 4 | `2x2` | - | 0.065 ± 0.000 | 0.029 ± 0.000 | 0.095 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 4 | `32x32` | - | 0.155 ± 0.002 | 0.082 ± 0.001 | 0.131 ± 0.001 | 0.035 ± 0.001 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 4 | `4x4` | - | 0.067 ± 0.000 | 0.030 ± 0.000 | 0.096 ± 0.002 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 4 | `8x8` | - | 0.072 ± 0.000 | 0.033 ± 0.000 | 0.096 ± 0.002 | 0.014 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 4 | `16x16` | - | 0.071 ± 0.000 | 0.041 ± 0.000 | 0.109 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 4 | `2x2` | - | 0.060 ± 0.000 | 0.029 ± 0.000 | 0.098 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 4 | `32x32` | - | 0.132 ± 0.001 | 0.084 ± 0.001 | 0.134 ± 0.001 | 0.034 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 4 | `4x4` | - | 0.061 ± 0.000 | 0.031 ± 0.000 | 0.100 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 4 | `8x8` | - | 0.065 ± 0.000 | 0.033 ± 0.000 | 0.100 ± 0.000 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 4 | `16x16,rhs=1` | - | 0.027 ± 0.000 | 0.028 ± 0.000 | 0.047 ± 0.000 | 0.014 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 4 | `2x2,rhs=1` | - | 0.024 ± 0.001 | 0.022 ± 0.000 | 0.043 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 4 | `32x32,rhs=1` | - | 0.031 ± 0.001 | 0.038 ± 0.000 | 0.053 ± 0.000 | 0.015 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 4 | `4x4,rhs=1` | - | 0.025 ± 0.001 | 0.023 ± 0.000 | 0.044 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 4 | `8x8,rhs=1` | - | 0.026 ± 0.001 | 0.025 ± 0.000 | 0.045 ± 0.000 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 4 | `16x16,rhs=1` | - | 0.033 ± 0.000 | 0.018 ± 0.000 | 0.218 ± 0.002 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 4 | `2x2,rhs=1` | - | 0.029 ± 0.000 | 0.015 ± 0.000 | 0.214 ± 0.002 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 4 | `32x32,rhs=1` | - | 0.040 ± 0.000 | 0.025 ± 0.000 | 0.232 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 4 | `4x4,rhs=1` | - | 0.029 ± 0.000 | 0.015 ± 0.000 | 0.213 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 4 | `8x8,rhs=1` | - | 0.030 ± 0.000 | 0.016 ± 0.000 | 0.214 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 4 | `16x16,rhs=1` | - | 0.028 ± 0.000 | 0.019 ± 0.000 | 0.095 ± 0.000 | 0.014 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 4 | `2x2,rhs=1` | - | 0.025 ± 0.000 | 0.015 ± 0.000 | 0.091 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 4 | `32x32,rhs=1` | - | 0.031 ± 0.000 | 0.026 ± 0.000 | 0.110 ± 0.001 | 0.014 ± 0.001 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 4 | `4x4,rhs=1` | - | 0.025 ± 0.000 | 0.015 ± 0.000 | 0.091 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 4 | `8x8,rhs=1` | - | 0.026 ± 0.000 | 0.016 ± 0.000 | 0.092 ± 0.001 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 4 | `16x16` | - | 0.054 ± 0.002 | 0.059 ± 0.000 | 0.072 ± 0.000 | 0.047 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 4 | `2x2` | - | 0.022 ± 0.001 | 0.013 ± 0.000 | 0.032 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 4 | `32x32` | - | 0.158 ± 0.001 | 0.201 ± 0.003 | 0.178 ± 0.000 | 0.136 ± 0.002 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 4 | `4x4` | - | 0.024 ± 0.000 | 0.017 ± 0.000 | 0.035 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 4 | `8x8` | - | 0.031 ± 0.000 | 0.026 ± 0.000 | 0.045 ± 0.000 | 0.015 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `16x16` | - | 0.090 ± 0.000 | 0.059 ± 0.000 | 0.171 ± 0.004 | 0.046 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `2x2` | - | 0.027 ± 0.000 | 0.014 ± 0.000 | 0.121 ± 0.002 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `32x32` | - | 0.296 ± 0.001 | 0.205 ± 0.002 | 0.294 ± 0.004 | 0.135 ± 0.001 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `4x4` | - | 0.031 ± 0.000 | 0.017 ± 0.000 | 0.124 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `8x8` | - | 0.044 ± 0.000 | 0.027 ± 0.000 | 0.135 ± 0.001 | 0.015 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `16x16` | - | 0.053 ± 0.000 | 0.059 ± 0.000 | 0.118 ± 0.001 | 0.046 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `2x2` | - | 0.022 ± 0.000 | 0.013 ± 0.000 | 0.075 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `32x32` | - | 0.161 ± 0.002 | 0.203 ± 0.001 | 0.226 ± 0.003 | 0.135 ± 0.001 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `4x4` | - | 0.024 ± 0.000 | 0.017 ± 0.000 | 0.080 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `8x8` | - | 0.030 ± 0.000 | 0.026 ± 0.000 | 0.088 ± 0.001 | 0.015 ± 0.000 | - | - |
| small | `matmul` | f64 | 4 | `16x16` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `matmul` | f64 | 4 | `2x2` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.005 ± 0.000 | - | - |
| small | `matmul` | f64 | 4 | `32x32` | - | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `matmul` | f64 | 4 | `4x4` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `matmul` | f64 | 4 | `64x64` | - | 0.007 ± 0.000 | 0.008 ± 0.000 | 0.017 ± 0.000 | 0.021 ± 0.001 | - | - |
| small | `matmul` | f64 | 4 | `8x8` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `qr` | f64 | 4 | `16x16` | - | 0.009 ± 0.000 | 0.008 ± 0.000 | 0.009 ± 0.000 | 0.013 ± 0.000 | - | - |
| small | `qr` | f64 | 4 | `2x2` | - | 0.004 ± 0.000 | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `qr` | f64 | 4 | `32x32` | - | 0.019 ± 0.000 | 0.018 ± 0.000 | 0.021 ± 0.000 | 0.022 ± 0.001 | - | - |
| small | `qr` | f64 | 4 | `4x4` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.008 ± 0.000 | - | - |
| small | `qr` | f64 | 4 | `8x8` | - | 0.006 ± 0.000 | 0.005 ± 0.000 | 0.006 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `16x16,rhs=1` | - | 0.007 ± 0.000 | 0.006 ± 0.000 | 0.013 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `16x16,rhs=4` | - | 0.007 ± 0.000 | 0.006 ± 0.000 | 0.013 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `2x2,rhs=1` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.011 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `2x2,rhs=4` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.011 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `32x32,rhs=1` | - | 0.010 ± 0.000 | 0.009 ± 0.000 | 0.018 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `32x32,rhs=4` | - | 0.010 ± 0.000 | 0.008 ± 0.000 | 0.021 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `4x4,rhs=1` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.011 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `4x4,rhs=4` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.011 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `8x8,rhs=1` | - | 0.005 ± 0.000 | 0.005 ± 0.000 | 0.011 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `8x8,rhs=4` | - | 0.006 ± 0.000 | 0.005 ± 0.000 | 0.012 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `svd` | f64 | 4 | `16x16` | - | 0.035 ± 0.000 | 0.034 ± 0.000 | 0.043 ± 0.000 | 0.049 ± 0.000 | - | - |
| small | `svd` | f64 | 4 | `2x2` | - | 0.005 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.010 ± 0.000 | - | - |
| small | `svd` | f64 | 4 | `32x32` | - | 0.129 ± 0.000 | 0.128 ± 0.000 | 0.144 ± 0.000 | 0.134 ± 0.000 | - | - |
| small | `svd` | f64 | 4 | `4x4` | - | 0.007 ± 0.000 | 0.006 ± 0.000 | 0.010 ± 0.000 | 0.012 ± 0.000 | - | - |
| small | `svd` | f64 | 4 | `8x8` | - | 0.013 ± 0.000 | 0.012 ± 0.000 | 0.017 ± 0.000 | 0.019 ± 0.000 | - | - |

### Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`16x16xbatch1024 (native batch layout)`): `tenferro-eager` is 12.0x faster than the slowest successful cell (`jax-cpu`, 0.802 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`16x16xbatch1024 (native batch layout)`): `tenferro-trace` is 11.5x faster than the slowest successful cell (`jax-cpu`, 0.802 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`16x16xbatch16 (native batch layout)`): `tenferro-eager` is 15.0x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`16x16xbatch16 (native batch layout)`): `tenferro-trace` is 13.2x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`16x16xbatch64 (native batch layout)`): `tenferro-eager` is 10.7x faster than the slowest successful cell (`jax-cpu`, 0.101 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch1024 (native batch layout)`): `tenferro-eager` is 27.7x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch1024 (native batch layout)`): `tenferro-trace` is 24.6x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch16 (native batch layout)`): `tenferro-eager` is 48.0x faster than the slowest successful cell (`jax-cpu`, 0.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch16 (native batch layout)`): `tenferro-trace` is 33.9x faster than the slowest successful cell (`jax-cpu`, 0.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch256 (native batch layout)`): `tenferro-eager` is 39.8x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch256 (native batch layout)`): `tenferro-trace` is 30.6x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch64 (native batch layout)`): `tenferro-eager` is 44.7x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch64 (native batch layout)`): `tenferro-trace` is 32.9x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch1024 (native batch layout)`): `tenferro-eager` is 17.0x faster than the slowest successful cell (`jax-cpu`, 0.180 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch1024 (native batch layout)`): `tenferro-trace` is 16.3x faster than the slowest successful cell (`jax-cpu`, 0.180 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch16 (native batch layout)`): `tenferro-eager` is 42.1x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch16 (native batch layout)`): `tenferro-trace` is 31.1x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch256 (native batch layout)`): `tenferro-eager` is 14.9x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch256 (native batch layout)`): `tenferro-trace` is 13.6x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch64 (native batch layout)`): `tenferro-eager` is 30.3x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch64 (native batch layout)`): `tenferro-trace` is 24.1x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`8x8xbatch16 (native batch layout)`): `tenferro-eager` is 25.2x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`8x8xbatch16 (native batch layout)`): `tenferro-trace` is 21.1x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`8x8xbatch64 (native batch layout)`): `tenferro-eager` is 13.2x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`8x8xbatch64 (native batch layout)`): `tenferro-trace` is 12.0x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=4, shape=`16x16xbatch1024 (native batch layout)`): `tenferro-eager` is 17.9x faster than the slowest successful cell (`pytorch-cpu`, 6.137 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=4, shape=`16x16xbatch1024 (native batch layout)`): `tenferro-trace` is 25.2x faster than the slowest successful cell (`pytorch-cpu`, 6.137 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=4, shape=`16x16xbatch256 (native batch layout)`): `tenferro-eager` is 14.5x faster than the slowest successful cell (`pytorch-cpu`, 1.625 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=4, shape=`16x16xbatch256 (native batch layout)`): `tenferro-trace` is 20.9x faster than the slowest successful cell (`pytorch-cpu`, 1.625 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=4, shape=`16x16xbatch64 (native batch layout)`): `tenferro-trace` is 13.2x faster than the slowest successful cell (`pytorch-cpu`, 0.456 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=4, shape=`4x4xbatch1024 (native batch layout)`): `tenferro-trace` is 13.6x faster than the slowest successful cell (`jax-cpu`, 0.531 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=4, shape=`8x8xbatch1024 (native batch layout)`): `tenferro-eager` is 30.1x faster than the slowest successful cell (`pytorch-cpu`, 4.595 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=4, shape=`8x8xbatch1024 (native batch layout)`): `tenferro-trace` is 39.4x faster than the slowest successful cell (`pytorch-cpu`, 4.595 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=4, shape=`8x8xbatch256 (native batch layout)`): `tenferro-eager` is 18.8x faster than the slowest successful cell (`pytorch-cpu`, 1.228 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=4, shape=`8x8xbatch256 (native batch layout)`): `tenferro-trace` is 27.1x faster than the slowest successful cell (`pytorch-cpu`, 1.228 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=4, shape=`8x8xbatch64 (native batch layout)`): `tenferro-trace` is 13.9x faster than the slowest successful cell (`pytorch-cpu`, 0.358 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`16x16`): `tenferro-eager` is 39.7x faster than the slowest successful cell (`jax-cpu`, 0.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`16x16`): `tenferro-trace` is 16.4x faster than the slowest successful cell (`jax-cpu`, 0.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`2x2`): `tenferro-eager` is 43.3x faster than the slowest successful cell (`jax-cpu`, 0.092 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`2x2`): `tenferro-trace` is 16.7x faster than the slowest successful cell (`jax-cpu`, 0.092 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`32x32`): `tenferro-eager` is 16.0x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`32x32`): `tenferro-trace` is 10.1x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`4x4`): `tenferro-eager` is 44.9x faster than the slowest successful cell (`jax-cpu`, 0.093 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`4x4`): `tenferro-trace` is 16.7x faster than the slowest successful cell (`jax-cpu`, 0.093 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`8x8`): `tenferro-eager` is 43.1x faster than the slowest successful cell (`jax-cpu`, 0.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`8x8`): `tenferro-trace` is 16.8x faster than the slowest successful cell (`jax-cpu`, 0.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`16x16`): `jax-cpu` is 10.5x faster than the slowest successful cell (`pytorch-cpu`, 0.146 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 14.5x faster than the slowest successful cell (`pytorch-cpu`, 0.134 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 13.1x faster than the slowest successful cell (`pytorch-cpu`, 0.132 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 11.7x faster than the slowest successful cell (`pytorch-cpu`, 0.107 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 10.7x faster than the slowest successful cell (`pytorch-cpu`, 0.108 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 10.6x faster than the slowest successful cell (`pytorch-cpu`, 0.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 11.5x faster than the slowest successful cell (`pytorch-cpu`, 0.098 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 10.2x faster than the slowest successful cell (`pytorch-cpu`, 0.100 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`16x16,rhs=1`): `jax-cpu` is 18.1x faster than the slowest successful cell (`pytorch-cpu`, 0.218 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`16x16,rhs=1`): `tenferro-trace` is 12.0x faster than the slowest successful cell (`pytorch-cpu`, 0.218 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`2x2,rhs=1`): `jax-cpu` is 23.6x faster than the slowest successful cell (`pytorch-cpu`, 0.214 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`2x2,rhs=1`): `tenferro-trace` is 14.2x faster than the slowest successful cell (`pytorch-cpu`, 0.214 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`32x32,rhs=1`): `jax-cpu` is 18.7x faster than the slowest successful cell (`pytorch-cpu`, 0.232 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`4x4,rhs=1`): `jax-cpu` is 23.2x faster than the slowest successful cell (`pytorch-cpu`, 0.213 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`4x4,rhs=1`): `tenferro-trace` is 14.4x faster than the slowest successful cell (`pytorch-cpu`, 0.213 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`8x8,rhs=1`): `jax-cpu` is 21.9x faster than the slowest successful cell (`pytorch-cpu`, 0.214 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`8x8,rhs=1`): `tenferro-trace` is 13.2x faster than the slowest successful cell (`pytorch-cpu`, 0.214 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_jvp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 13.4x faster than the slowest successful cell (`pytorch-cpu`, 0.121 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_jvp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 10.5x faster than the slowest successful cell (`pytorch-cpu`, 0.124 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

### Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

No cell exceeded the conservative physical bound by more than 10x.

## Threads: 8

Source report: `data/results/evo2-zen5-16c/cpu/einsum/20261221_105046/cpu_ops_report.md`.


- Suite: `cpu/cpu_ops`
- Target profile: `evo2-zen5-16c`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/evo2-zen5-16c/cpu/einsum/20261221_105046/run.yaml`
- Timestamp: `2026-12-21T01:50:46.289497+00:00`

Latest run: `./scripts/run_all.sh 8`.

This file is generated from one CPU ops run under `data/results/evo2-zen5-16c/cpu/einsum/20261221_105046`.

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
  - linked BLAS/LAPACK libs: `/home/shinaoka/work/evo2-refresh-495-527-2026-12-21/checkout/.venv/lib/python3.12/site-packages/torch/lib/libgomp.so.1`
- JAX: dot backend `xla_cpu`, version `0.10.1`, jaxlib `0.10.1`, default backend `cpu`, LAPACK provider `none_detected`


- CSV: `data/results/evo2-zen5-16c/cpu/einsum/20261221_105046/cpu_ops_t8_20261221_105046.csv`

### CPU Benchmark Items

Small rows use time/memory-bounded batches, normalized per operation. Tenferro eager/trace share a CPU execution scope outside timing. Eager primal and backward rows reuse a borrowed session entered before sampling. A backward row times the forward pass plus `EagerTensor::backward` run through that session's engine, one operation per sample; its gradients are checked against scalar references before timing, and accumulated gradients are cleared after every sample, outside timing. Raw JSONL records contain batch durations and operation counts.

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| batched | `batched_eigh` | f64 | 8 | `16x16xbatch1024 (native batch layout)` | - | 2.376 ± 0.008 | 2.385 ± 0.009 | 18.057 ± 0.031 | 5.122 ± 0.154 | - | - |
| batched | `batched_eigh` | f64 | 8 | `16x16xbatch16 (native batch layout)` | - | 0.044 ± 0.000 | 0.043 ± 0.000 | 0.272 ± 0.001 | 0.246 ± 0.003 | - | - |
| batched | `batched_eigh` | f64 | 8 | `16x16xbatch256 (native batch layout)` | - | 0.595 ± 0.001 | 0.596 ± 0.002 | 4.558 ± 0.004 | 1.657 ± 0.078 | - | - |
| batched | `batched_eigh` | f64 | 8 | `16x16xbatch64 (native batch layout)` | - | 0.155 ± 0.000 | 0.153 ± 0.000 | 1.116 ± 0.001 | 0.403 ± 0.015 | - | - |
| batched | `batched_eigh` | f64 | 8 | `2x2xbatch1024 (native batch layout)` | - | 0.394 ± 0.000 | 0.393 ± 0.001 | 0.335 ± 0.001 | 0.285 ± 0.001 | - | - |
| batched | `batched_eigh` | f64 | 8 | `2x2xbatch16 (native batch layout)` | - | 0.010 ± 0.000 | 0.010 ± 0.000 | 0.011 ± 0.000 | 0.011 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 8 | `2x2xbatch256 (native batch layout)` | - | 0.102 ± 0.000 | 0.101 ± 0.000 | 0.088 ± 0.000 | 0.075 ± 0.001 | - | - |
| batched | `batched_eigh` | f64 | 8 | `2x2xbatch64 (native batch layout)` | - | 0.029 ± 0.000 | 0.028 ± 0.000 | 0.026 ± 0.000 | 0.022 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 8 | `4x4xbatch1024 (native batch layout)` | - | 0.236 ± 0.000 | 0.232 ± 0.000 | 1.729 ± 0.004 | 1.166 ± 0.012 | - | - |
| batched | `batched_eigh` | f64 | 8 | `4x4xbatch16 (native batch layout)` | - | 0.032 ± 0.000 | 0.031 ± 0.000 | 0.033 ± 0.000 | 0.035 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 8 | `4x4xbatch256 (native batch layout)` | - | 0.450 ± 0.000 | 0.448 ± 0.000 | 0.436 ± 0.001 | 0.444 ± 0.001 | - | - |
| batched | `batched_eigh` | f64 | 8 | `4x4xbatch64 (native batch layout)` | - | 0.116 ± 0.000 | 0.114 ± 0.000 | 0.113 ± 0.000 | 0.115 ± 0.001 | - | - |
| batched | `batched_eigh` | f64 | 8 | `8x8xbatch1024 (native batch layout)` | - | 0.670 ± 0.001 | 0.667 ± 0.002 | 5.245 ± 0.008 | 2.311 ± 0.151 | - | - |
| batched | `batched_eigh` | f64 | 8 | `8x8xbatch16 (native batch layout)` | - | 0.084 ± 0.000 | 0.083 ± 0.000 | 0.087 ± 0.000 | 0.097 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 8 | `8x8xbatch256 (native batch layout)` | - | 0.173 ± 0.000 | 0.171 ± 0.000 | 1.324 ± 0.001 | 0.577 ± 0.010 | - | - |
| batched | `batched_eigh` | f64 | 8 | `8x8xbatch64 (native batch layout)` | - | 0.049 ± 0.000 | 0.048 ± 0.000 | 0.333 ± 0.001 | 0.375 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `16x16xbatch1024 (native batch layout)` | - | 0.035 ± 0.000 | 0.037 ± 0.000 | 0.130 ± 0.002 | 0.823 ± 0.022 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `16x16xbatch16 (native batch layout)` | - | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.013 ± 0.000 | 0.097 ± 0.000 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `16x16xbatch256 (native batch layout)` | - | 0.014 ± 0.000 | 0.014 ± 0.000 | 0.036 ± 0.001 | 0.163 ± 0.002 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `16x16xbatch64 (native batch layout)` | - | 0.008 ± 0.000 | 0.009 ± 0.000 | 0.018 ± 0.000 | 0.102 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `2x2xbatch1024 (native batch layout)` | - | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.029 ± 0.000 | 0.097 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `2x2xbatch16 (native batch layout)` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.010 ± 0.000 | 0.094 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `2x2xbatch256 (native batch layout)` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.014 ± 0.000 | 0.097 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `2x2xbatch64 (native batch layout)` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.011 ± 0.000 | 0.096 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `4x4xbatch1024 (native batch layout)` | - | 0.009 ± 0.000 | 0.009 ± 0.000 | 0.043 ± 0.000 | 0.182 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `4x4xbatch16 (native batch layout)` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.011 ± 0.000 | 0.096 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `4x4xbatch256 (native batch layout)` | - | 0.007 ± 0.000 | 0.007 ± 0.000 | 0.034 ± 0.000 | 0.097 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `4x4xbatch64 (native batch layout)` | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.016 ± 0.000 | 0.097 ± 0.000 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `8x8xbatch1024 (native batch layout)` | - | 0.020 ± 0.000 | 0.020 ± 0.000 | 0.034 ± 0.000 | 0.296 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `8x8xbatch16 (native batch layout)` | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.011 ± 0.000 | 0.096 ± 0.000 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `8x8xbatch256 (native batch layout)` | - | 0.010 ± 0.000 | 0.010 ± 0.000 | 0.018 ± 0.000 | 0.103 ± 0.002 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `8x8xbatch64 (native batch layout)` | - | 0.007 ± 0.000 | 0.008 ± 0.000 | 0.013 ± 0.000 | 0.098 ± 0.001 | - | - |
| batched | `batched_qr` | f64 | 8 | `16x16xbatch1024 (native batch layout)` | - | 0.570 ± 0.002 | 0.566 ± 0.001 | 3.643 ± 0.019 | 1.541 ± 0.353 | - | - |
| batched | `batched_qr` | f64 | 8 | `16x16xbatch16 (native batch layout)` | - | 0.017 ± 0.000 | 0.016 ± 0.000 | 0.064 ± 0.000 | 0.090 ± 0.001 | - | - |
| batched | `batched_qr` | f64 | 8 | `16x16xbatch256 (native batch layout)` | - | 0.147 ± 0.000 | 0.146 ± 0.001 | 0.929 ± 0.003 | 0.357 ± 0.031 | - | - |
| batched | `batched_qr` | f64 | 8 | `16x16xbatch64 (native batch layout)` | - | 0.043 ± 0.000 | 0.042 ± 0.000 | 0.241 ± 0.001 | 0.241 ± 0.002 | - | - |
| batched | `batched_qr` | f64 | 8 | `2x2xbatch1024 (native batch layout)` | - | 0.239 ± 0.003 | 0.238 ± 0.000 | 0.135 ± 0.000 | 0.220 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 8 | `2x2xbatch16 (native batch layout)` | - | 0.008 ± 0.000 | 0.007 ± 0.000 | 0.007 ± 0.000 | 0.010 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 8 | `2x2xbatch256 (native batch layout)` | - | 0.064 ± 0.000 | 0.062 ± 0.000 | 0.038 ± 0.000 | 0.058 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 8 | `2x2xbatch64 (native batch layout)` | - | 0.019 ± 0.000 | 0.018 ± 0.000 | 0.013 ± 0.000 | 0.021 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 8 | `4x4xbatch1024 (native batch layout)` | - | 0.083 ± 0.000 | 0.080 ± 0.000 | 0.412 ± 0.002 | 0.650 ± 0.002 | - | - |
| batched | `batched_qr` | f64 | 8 | `4x4xbatch16 (native batch layout)` | - | 0.013 ± 0.000 | 0.012 ± 0.000 | 0.012 ± 0.000 | 0.017 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 8 | `4x4xbatch256 (native batch layout)` | - | 0.138 ± 0.000 | 0.137 ± 0.000 | 0.108 ± 0.000 | 0.165 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 8 | `4x4xbatch64 (native batch layout)` | - | 0.038 ± 0.000 | 0.037 ± 0.000 | 0.031 ± 0.000 | 0.044 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 8 | `8x8xbatch1024 (native batch layout)` | - | 0.208 ± 0.001 | 0.205 ± 0.001 | 1.072 ± 0.001 | 0.636 ± 0.014 | - | - |
| batched | `batched_qr` | f64 | 8 | `8x8xbatch16 (native batch layout)` | - | 0.028 ± 0.000 | 0.027 ± 0.000 | 0.022 ± 0.000 | 0.033 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 8 | `8x8xbatch256 (native batch layout)` | - | 0.057 ± 0.000 | 0.056 ± 0.000 | 0.279 ± 0.000 | 0.456 ± 0.001 | - | - |
| batched | `batched_qr` | f64 | 8 | `8x8xbatch64 (native batch layout)` | - | 0.097 ± 0.002 | 0.097 ± 0.000 | 0.074 ± 0.000 | 0.117 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 8 | `16x16xbatch1024 (native batch layout),rhs=1` | - | 0.214 ± 0.002 | 0.261 ± 0.003 | 0.473 ± 0.006 | 1.256 ± 0.098 | - | - |
| batched | `batched_solve` | f64 | 8 | `16x16xbatch16 (native batch layout),rhs=1` | - | 0.030 ± 0.000 | 0.028 ± 0.000 | 0.023 ± 0.000 | 0.039 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 8 | `16x16xbatch256 (native batch layout),rhs=1` | - | 0.061 ± 0.000 | 0.068 ± 0.001 | 0.141 ± 0.000 | 0.345 ± 0.053 | - | - |
| batched | `batched_solve` | f64 | 8 | `16x16xbatch64 (native batch layout),rhs=1` | - | 0.023 ± 0.000 | 0.022 ± 0.000 | 0.049 ± 0.000 | 0.131 ± 0.003 | - | - |
| batched | `batched_solve` | f64 | 8 | `2x2xbatch1024 (native batch layout),rhs=1` | - | 0.150 ± 0.000 | 0.114 ± 0.000 | 0.054 ± 0.000 | 0.230 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 8 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.007 ± 0.000 | 0.006 ± 0.000 | 0.013 ± 0.000 | 0.010 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 8 | `2x2xbatch256 (native batch layout),rhs=1` | - | 0.042 ± 0.000 | 0.032 ± 0.000 | 0.024 ± 0.000 | 0.062 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 8 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.014 ± 0.000 | 0.011 ± 0.000 | 0.016 ± 0.000 | 0.019 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 8 | `4x4xbatch1024 (native batch layout),rhs=1` | - | 0.037 ± 0.001 | 0.046 ± 0.001 | 0.075 ± 0.000 | 0.327 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 8 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.009 ± 0.000 | 0.007 ± 0.000 | 0.015 ± 0.000 | 0.013 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 8 | `4x4xbatch256 (native batch layout),rhs=1` | - | 0.058 ± 0.000 | 0.049 ± 0.000 | 0.029 ± 0.000 | 0.086 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 8 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.019 ± 0.000 | 0.015 ± 0.000 | 0.018 ± 0.000 | 0.026 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 8 | `8x8xbatch1024 (native batch layout),rhs=1` | - | 0.084 ± 0.001 | 0.092 ± 0.001 | 0.208 ± 0.001 | 0.635 ± 0.012 | - | - |
| batched | `batched_solve` | f64 | 8 | `8x8xbatch16 (native batch layout),rhs=1` | - | 0.014 ± 0.000 | 0.012 ± 0.000 | 0.018 ± 0.000 | 0.014 ± 0.001 | - | - |
| batched | `batched_solve` | f64 | 8 | `8x8xbatch256 (native batch layout),rhs=1` | - | 0.028 ± 0.000 | 0.029 ± 0.001 | 0.067 ± 0.000 | 0.171 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 8 | `8x8xbatch64 (native batch layout),rhs=1` | - | 0.041 ± 0.000 | 0.036 ± 0.001 | 0.027 ± 0.000 | 0.048 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 8 | `16x16xbatch1024 (native batch layout)` | - | 4.119 ± 0.009 | 4.167 ± 0.009 | 39.818 ± 0.029 | 6.193 ± 0.971 | - | - |
| batched | `batched_svd` | f64 | 8 | `16x16xbatch16 (native batch layout)` | - | 0.072 ± 0.000 | 0.071 ± 0.000 | 0.614 ± 0.002 | 0.254 ± 0.021 | - | - |
| batched | `batched_svd` | f64 | 8 | `16x16xbatch256 (native batch layout)` | - | 1.034 ± 0.001 | 1.039 ± 0.001 | 10.022 ± 0.011 | 2.531 ± 0.613 | - | - |
| batched | `batched_svd` | f64 | 8 | `16x16xbatch64 (native batch layout)` | - | 0.265 ± 0.000 | 0.264 ± 0.000 | 2.483 ± 0.003 | 0.456 ± 0.060 | - | - |
| batched | `batched_svd` | f64 | 8 | `2x2xbatch1024 (native batch layout)` | - | 0.905 ± 0.002 | 0.904 ± 0.002 | 0.892 ± 0.002 | 1.034 ± 0.011 | - | - |
| batched | `batched_svd` | f64 | 8 | `2x2xbatch16 (native batch layout)` | - | 0.019 ± 0.000 | 0.018 ± 0.000 | 0.020 ± 0.000 | 0.025 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 8 | `2x2xbatch256 (native batch layout)` | - | 0.230 ± 0.001 | 0.230 ± 0.000 | 0.228 ± 0.001 | 0.261 ± 0.003 | - | - |
| batched | `batched_svd` | f64 | 8 | `2x2xbatch64 (native batch layout)` | - | 0.061 ± 0.000 | 0.060 ± 0.000 | 0.062 ± 0.000 | 0.073 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 8 | `4x4xbatch1024 (native batch layout)` | - | 0.382 ± 0.001 | 0.382 ± 0.000 | 3.588 ± 0.004 | 1.103 ± 0.005 | - | - |
| batched | `batched_svd` | f64 | 8 | `4x4xbatch16 (native batch layout)` | - | 0.049 ± 0.000 | 0.049 ± 0.000 | 0.062 ± 0.000 | 0.061 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 8 | `4x4xbatch256 (native batch layout)` | - | 0.737 ± 0.000 | 0.736 ± 0.001 | 0.902 ± 0.001 | 0.845 ± 0.003 | - | - |
| batched | `batched_svd` | f64 | 8 | `4x4xbatch64 (native batch layout)` | - | 0.188 ± 0.000 | 0.187 ± 0.000 | 0.230 ± 0.001 | 0.212 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 8 | `8x8xbatch1024 (native batch layout)` | - | 1.143 ± 0.001 | 1.147 ± 0.001 | 12.224 ± 0.015 | 2.807 ± 0.654 | - | - |
| batched | `batched_svd` | f64 | 8 | `8x8xbatch16 (native batch layout)` | - | 0.144 ± 0.000 | 0.143 ± 0.000 | 0.196 ± 0.001 | 0.171 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 8 | `8x8xbatch256 (native batch layout)` | - | 0.293 ± 0.000 | 0.293 ± 0.000 | 3.059 ± 0.005 | 0.590 ± 0.065 | - | - |
| batched | `batched_svd` | f64 | 8 | `8x8xbatch64 (native batch layout)` | - | 0.080 ± 0.000 | 0.079 ± 0.000 | 0.770 ± 0.002 | 0.463 ± 0.008 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `16x16xbatch1024 (native batch layout)` | - | 0.232 ± 0.002 | 0.134 ± 0.001 | 5.936 ± 0.041 | 1.967 ± 0.055 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `16x16xbatch16 (native batch layout)` | - | 0.035 ± 0.001 | 0.023 ± 0.000 | 0.168 ± 0.001 | 0.034 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `16x16xbatch256 (native batch layout)` | - | 0.089 ± 0.001 | 0.055 ± 0.000 | 1.624 ± 0.004 | 0.493 ± 0.007 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `16x16xbatch64 (native batch layout)` | - | 0.048 ± 0.001 | 0.030 ± 0.000 | 0.451 ± 0.003 | 0.123 ± 0.002 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `2x2xbatch1024 (native batch layout)` | - | 0.025 ± 0.000 | 0.015 ± 0.000 | 0.126 ± 0.000 | 0.016 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `2x2xbatch16 (native batch layout)` | - | 0.018 ± 0.000 | 0.009 ± 0.000 | 0.068 ± 0.000 | 0.008 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `2x2xbatch256 (native batch layout)` | - | 0.021 ± 0.000 | 0.010 ± 0.000 | 0.082 ± 0.000 | 0.014 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `2x2xbatch64 (native batch layout)` | - | 0.019 ± 0.000 | 0.009 ± 0.000 | 0.071 ± 0.000 | 0.010 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `4x4xbatch1024 (native batch layout)` | - | 0.052 ± 0.001 | 0.032 ± 0.000 | 0.174 ± 0.002 | 0.534 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `4x4xbatch16 (native batch layout)` | - | 0.020 ± 0.000 | 0.010 ± 0.000 | 0.072 ± 0.000 | 0.013 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `4x4xbatch256 (native batch layout)` | - | 0.036 ± 0.000 | 0.025 ± 0.000 | 0.143 ± 0.000 | 0.137 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `4x4xbatch64 (native batch layout)` | - | 0.023 ± 0.000 | 0.013 ± 0.000 | 0.087 ± 0.000 | 0.038 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `8x8xbatch1024 (native batch layout)` | - | 0.110 ± 0.001 | 0.077 ± 0.000 | 4.684 ± 0.018 | 0.856 ± 0.003 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `8x8xbatch16 (native batch layout)` | - | 0.025 ± 0.000 | 0.015 ± 0.000 | 0.143 ± 0.000 | 0.017 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `8x8xbatch256 (native batch layout)` | - | 0.053 ± 0.001 | 0.035 ± 0.000 | 1.233 ± 0.011 | 0.211 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `8x8xbatch64 (native batch layout)` | - | 0.038 ± 0.001 | 0.026 ± 0.000 | 0.355 ± 0.001 | 0.057 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `16x16xbatch1024 (native batch layout),rhs=1` | - | 0.456 ± 0.003 | 1.069 ± 0.002 | 0.944 ± 0.005 | 2.521 ± 0.129 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `16x16xbatch16 (native batch layout),rhs=1` | - | 0.062 ± 0.000 | 0.112 ± 0.000 | 0.080 ± 0.000 | 0.063 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `16x16xbatch256 (native batch layout),rhs=1` | - | 0.141 ± 0.000 | 0.297 ± 0.004 | 0.351 ± 0.001 | 0.665 ± 0.020 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `16x16xbatch64 (native batch layout),rhs=1` | - | 0.088 ± 0.001 | 0.159 ± 0.006 | 0.166 ± 0.001 | 0.217 ± 0.008 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `2x2xbatch1024 (native batch layout),rhs=1` | - | 0.272 ± 0.002 | 0.531 ± 0.001 | 0.133 ± 0.000 | 0.470 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.029 ± 0.000 | 0.031 ± 0.000 | 0.051 ± 0.000 | 0.019 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `2x2xbatch256 (native batch layout),rhs=1` | - | 0.088 ± 0.001 | 0.150 ± 0.000 | 0.071 ± 0.000 | 0.124 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.041 ± 0.000 | 0.055 ± 0.000 | 0.056 ± 0.000 | 0.036 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `4x4xbatch1024 (native batch layout),rhs=1` | - | 0.215 ± 0.002 | 0.350 ± 0.001 | 0.215 ± 0.001 | 0.660 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.031 ± 0.000 | 0.035 ± 0.000 | 0.053 ± 0.000 | 0.017 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `4x4xbatch256 (native batch layout),rhs=1` | - | 0.108 ± 0.001 | 0.210 ± 0.000 | 0.091 ± 0.000 | 0.172 ± 0.002 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.047 ± 0.001 | 0.070 ± 0.000 | 0.061 ± 0.000 | 0.050 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `8x8xbatch1024 (native batch layout),rhs=1` | - | 0.190 ± 0.003 | 0.410 ± 0.004 | 0.540 ± 0.002 | 1.185 ± 0.043 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `8x8xbatch16 (native batch layout),rhs=1` | - | 0.039 ± 0.001 | 0.055 ± 0.000 | 0.062 ± 0.000 | 0.028 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `8x8xbatch256 (native batch layout),rhs=1` | - | 0.125 ± 0.001 | 0.218 ± 0.001 | 0.217 ± 0.001 | 0.310 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `8x8xbatch64 (native batch layout),rhs=1` | - | 0.078 ± 0.001 | 0.150 ± 0.000 | 0.092 ± 0.000 | 0.086 ± 0.001 | - | - |
| large | `eigh` | f64 | 8 | `1024x1024` | - | 21.472 ± 0.063 | 21.565 ± 0.045 | 80.123 ± 31.369 | 141.045 ± 33.436 | - | - |
| large | `eigh` | f64 | 8 | `128x128` | - | 1.164 ± 0.002 | 1.183 ± 0.002 | 0.982 ± 0.035 | 1.265 ± 0.030 | - | - |
| large | `eigh` | f64 | 8 | `256x256` | - | 3.875 ± 0.014 | 3.800 ± 0.068 | 3.657 ± 0.146 | 5.076 ± 0.127 | - | - |
| large | `eigh` | f64 | 8 | `512x512` | - | 4.437 ± 0.014 | 4.366 ± 0.012 | 12.933 ± 0.111 | 25.377 ± 0.627 | - | - |
| large | `eigh` | f64 | 8 | `64x64` | - | 0.257 ± 0.000 | 0.255 ± 0.001 | 0.187 ± 0.001 | 0.295 ± 0.000 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 8 | `1024x1024` | - | 56.701 ± 0.259 | 54.728 ± 0.877 | 88.784 ± 1.895 | 108.760 ± 6.558 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 8 | `256x256` | - | 8.082 ± 0.057 | 6.099 ± 0.020 | 3.185 ± 0.297 | 5.739 ± 0.491 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 8 | `512x512` | - | 10.226 ± 0.021 | 12.098 ± 0.043 | 14.451 ± 0.040 | 25.955 ± 1.285 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 8 | `1024x1024` | - | 31.855 ± 0.267 | 53.799 ± 0.898 | 63.596 ± 0.350 | 108.251 ± 3.380 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 8 | `256x256` | - | 4.099 ± 0.028 | 6.107 ± 0.024 | 2.860 ± 0.014 | 5.758 ± 0.075 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 8 | `512x512` | - | 5.838 ± 0.083 | 12.002 ± 0.022 | 11.482 ± 0.048 | 25.550 ± 1.531 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 8 | `1024x1024` | - | 50.370 ± 0.309 | 28.878 ± 0.033 | 107.956 ± 3.004 | 44.325 ± 2.812 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 8 | `256x256` | - | 1.836 ± 0.006 | 1.312 ± 0.004 | 2.522 ± 0.024 | 1.386 ± 0.135 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 8 | `512x512` | - | 8.527 ± 0.083 | 5.367 ± 0.013 | 17.319 ± 0.260 | 6.942 ± 0.271 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 8 | `1024x1024` | - | 49.828 ± 1.557 | 32.288 ± 0.248 | 49.890 ± 1.228 | 42.549 ± 3.512 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 8 | `256x256` | - | 1.523 ± 0.005 | 1.355 ± 0.006 | 1.292 ± 0.009 | 1.425 ± 0.074 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 8 | `512x512` | - | 7.338 ± 0.034 | 6.101 ± 0.035 | 7.573 ± 0.209 | 7.415 ± 0.199 | - | - |
| large | `grad_sum_matmul` | f64 | 8 | `1024x1024` | - | 3.197 ± 0.009 | 3.190 ± 0.006 | 9.890 ± 0.025 | 7.596 ± 0.169 | - | - |
| large | `grad_sum_matmul` | f64 | 8 | `128x128` | - | 0.017 ± 0.000 | 0.017 ± 0.000 | 0.034 ± 0.000 | 0.091 ± 0.008 | - | - |
| large | `grad_sum_matmul` | f64 | 8 | `256x256` | - | 0.067 ± 0.000 | 0.067 ± 0.001 | 0.153 ± 0.001 | 0.262 ± 0.027 | - | - |
| large | `grad_sum_matmul` | f64 | 8 | `512x512` | - | 0.440 ± 0.005 | 0.437 ± 0.005 | 1.648 ± 0.010 | 1.408 ± 0.230 | - | - |
| large | `grad_sum_matmul` | f64 | 8 | `64x64` | - | 0.009 ± 0.000 | 0.009 ± 0.000 | 0.013 ± 0.000 | 0.023 ± 0.008 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 8 | `1024x1024` | - | 12.369 ± 0.102 | 11.226 ± 0.160 | 27.321 ± 0.105 | 22.333 ± 1.192 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 8 | `128x128` | - | 0.071 ± 0.001 | 0.047 ± 0.000 | 0.121 ± 0.001 | 0.138 ± 0.005 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 8 | `256x256` | - | 0.243 ± 0.002 | 0.208 ± 0.001 | 0.483 ± 0.002 | 0.542 ± 0.105 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 8 | `512x512` | - | 1.601 ± 0.025 | 1.629 ± 0.051 | 4.316 ± 0.013 | 3.271 ± 0.224 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 8 | `64x64` | - | 0.037 ± 0.001 | 0.024 ± 0.000 | 0.055 ± 0.000 | 0.052 ± 0.000 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 8 | `1024x1024` | - | 76.793 ± 0.337 | 46.054 ± 0.307 | 78.800 ± 0.596 | 86.276 ± 5.593 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 8 | `256x256` | - | 2.571 ± 0.015 | 2.026 ± 0.006 | 2.238 ± 0.012 | 2.970 ± 0.367 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 8 | `512x512` | - | 12.896 ± 0.200 | 9.138 ± 0.040 | 14.259 ± 0.205 | 16.979 ± 0.981 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 8 | `1024x1024` | - | 63.746 ± 0.415 | 46.671 ± 0.169 | 76.797 ± 0.335 | 84.592 ± 4.612 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 8 | `256x256` | - | 1.832 ± 0.008 | 2.021 ± 0.008 | 2.332 ± 0.016 | 3.329 ± 0.109 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 8 | `512x512` | - | 10.384 ± 0.034 | 9.007 ± 0.042 | 15.253 ± 0.422 | 17.362 ± 2.132 | - | - |
| large | `grad_sum_solve_backward` | f64 | 8 | `1024x1024,rhs=1` | - | 3.060 ± 0.009 | 8.712 ± 0.012 | 6.651 ± 0.073 | 8.682 ± 3.040 | - | - |
| large | `grad_sum_solve_backward` | f64 | 8 | `128x128,rhs=1` | - | 0.094 ± 0.001 | 0.205 ± 0.006 | 0.170 ± 0.001 | 0.126 ± 0.002 | - | - |
| large | `grad_sum_solve_backward` | f64 | 8 | `256x256,rhs=1` | - | 0.249 ± 0.005 | 0.611 ± 0.006 | 0.509 ± 0.014 | 0.757 ± 0.319 | - | - |
| large | `grad_sum_solve_backward` | f64 | 8 | `512x512,rhs=1` | - | 0.701 ± 0.115 | 2.070 ± 0.005 | 1.800 ± 0.026 | 2.254 ± 0.186 | - | - |
| large | `grad_sum_solve_backward` | f64 | 8 | `64x64,rhs=1` | - | 0.052 ± 0.001 | 0.086 ± 0.000 | 0.073 ± 0.000 | 0.042 ± 0.001 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 8 | `1024x1024,rhs=1` | - | 6.226 ± 0.028 | 5.864 ± 0.008 | 5.514 ± 0.030 | 7.193 ± 0.300 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 8 | `256x256,rhs=1` | - | 0.443 ± 0.003 | 0.391 ± 0.001 | 0.594 ± 0.081 | 0.547 ± 0.041 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 8 | `512x512,rhs=1` | - | 1.430 ± 0.013 | 1.355 ± 0.010 | 1.552 ± 0.022 | 2.009 ± 0.127 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 8 | `1024x1024,rhs=1` | - | 2.779 ± 0.011 | 5.643 ± 0.012 | 9.034 ± 0.027 | 6.650 ± 0.804 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 8 | `256x256,rhs=1` | - | 0.239 ± 0.001 | 0.399 ± 0.001 | 0.588 ± 0.015 | 0.544 ± 0.051 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 8 | `512x512,rhs=1` | - | 0.706 ± 0.002 | 1.339 ± 0.004 | 2.162 ± 0.014 | 2.006 ± 0.170 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 8 | `1024x1024` | - | 112.319 ± 0.388 | 174.065 ± 0.960 | 215.233 ± 0.980 | 319.865 ± 9.899 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 8 | `128x128` | - | 1.847 ± 0.004 | 2.710 ± 0.010 | 2.023 ± 0.004 | 2.625 ± 0.533 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 8 | `256x256` | - | 9.120 ± 0.046 | 13.814 ± 0.061 | 9.285 ± 0.017 | 11.193 ± 1.364 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 8 | `512x512` | - | 22.339 ± 0.041 | 36.086 ± 0.040 | 50.784 ± 1.449 | 75.544 ± 2.982 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 8 | `64x64` | - | 0.501 ± 0.002 | 0.690 ± 0.001 | 0.527 ± 0.003 | 0.507 ± 0.007 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 8 | `1024x1024` | - | 226.457 ± 0.615 | 160.932 ± 0.330 | 236.096 ± 1.452 | 311.227 ± 6.380 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 8 | `256x256` | - | 17.965 ± 0.116 | 13.571 ± 0.210 | 12.072 ± 0.913 | 10.787 ± 1.034 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 8 | `512x512` | - | 44.670 ± 0.078 | 36.373 ± 0.131 | 47.708 ± 0.121 | 73.765 ± 1.509 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 8 | `1024x1024` | - | 112.433 ± 0.200 | 173.599 ± 1.487 | 207.232 ± 1.794 | 319.008 ± 8.663 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 8 | `256x256` | - | 9.131 ± 0.034 | 13.866 ± 0.022 | 9.284 ± 0.028 | 11.315 ± 0.282 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 8 | `512x512` | - | 22.356 ± 0.037 | 35.989 ± 0.079 | 48.606 ± 0.146 | 76.678 ± 5.918 | - | - |
| large | `matmul` | f64 | 8 | `1024x1024` | - | 3.172 ± 0.009 | 3.161 ± 0.005 | 9.344 ± 0.046 | 7.157 ± 0.186 | - | - |
| large | `matmul` | f64 | 8 | `128x128` | - | 0.014 ± 0.000 | 0.014 ± 0.000 | 0.037 ± 0.001 | 0.067 ± 0.017 | - | - |
| large | `matmul` | f64 | 8 | `256x256` | - | 0.059 ± 0.000 | 0.059 ± 0.001 | 0.168 ± 0.002 | 0.244 ± 0.044 | - | - |
| large | `matmul` | f64 | 8 | `512x512` | - | 0.423 ± 0.006 | 0.421 ± 0.004 | 1.576 ± 0.009 | 1.144 ± 0.140 | - | - |
| large | `matmul_rect` | f64 | 8 | `1024x256 * 256x1024` | - | 0.815 ± 0.005 | 0.807 ± 0.005 | 2.332 ± 0.009 | 1.993 ± 0.218 | - | - |
| large | `matmul_rect` | f64 | 8 | `256x1024 * 1024x256` | - | 0.216 ± 0.002 | 0.214 ± 0.001 | 0.530 ± 0.005 | 0.679 ± 0.043 | - | - |
| large | `qr` | f64 | 8 | `1024x1024` | - | 11.926 ± 0.046 | 11.688 ± 0.059 | 33.360 ± 0.106 | 53.046 ± 5.552 | - | - |
| large | `qr` | f64 | 8 | `128x128` | - | 0.270 ± 0.002 | 0.269 ± 0.000 | 0.291 ± 0.001 | 0.566 ± 0.035 | - | - |
| large | `qr` | f64 | 8 | `256x256` | - | 0.716 ± 0.006 | 0.704 ± 0.003 | 1.224 ± 0.002 | 2.565 ± 0.226 | - | - |
| large | `qr` | f64 | 8 | `512x512` | - | 2.631 ± 0.025 | 2.594 ± 0.019 | 7.086 ± 0.033 | 13.056 ± 0.655 | - | - |
| large | `qr` | f64 | 8 | `64x64` | - | 0.061 ± 0.000 | 0.060 ± 0.000 | 0.106 ± 0.000 | 0.077 ± 0.018 | - | - |
| large | `solve` | f64 | 8 | `1024x1024,rhs=1` | - | 3.031 ± 0.007 | 2.566 ± 0.009 | 5.697 ± 0.052 | 8.014 ± 2.411 | - | - |
| large | `solve` | f64 | 8 | `1024x1024,rhs=16` | - | 3.295 ± 0.010 | 2.711 ± 0.008 | 6.053 ± 0.050 | 15.868 ± 23.190 | - | - |
| large | `solve` | f64 | 8 | `1024x1024,rhs=64` | - | 4.127 ± 0.013 | 3.349 ± 0.008 | 7.462 ± 0.078 | 12.287 ± 12.932 | - | - |
| large | `solve` | f64 | 8 | `128x128,rhs=1` | - | 0.067 ± 0.001 | 0.060 ± 0.000 | 0.116 ± 0.000 | 0.106 ± 0.003 | - | - |
| large | `solve` | f64 | 8 | `128x128,rhs=16` | - | 0.083 ± 0.001 | 0.070 ± 0.001 | 0.143 ± 0.003 | 0.185 ± 0.003 | - | - |
| large | `solve` | f64 | 8 | `128x128,rhs=64` | - | 0.136 ± 0.002 | 0.099 ± 0.002 | 0.164 ± 0.002 | 0.209 ± 0.003 | - | - |
| large | `solve` | f64 | 8 | `256x256,rhs=1` | - | 0.204 ± 0.001 | 0.186 ± 0.001 | 0.399 ± 0.003 | 0.808 ± 1.480 | - | - |
| large | `solve` | f64 | 8 | `256x256,rhs=16` | - | 0.238 ± 0.004 | 0.206 ± 0.006 | 0.458 ± 0.013 | 0.727 ± 0.046 | - | - |
| large | `solve` | f64 | 8 | `256x256,rhs=64` | - | 0.362 ± 0.002 | 0.282 ± 0.003 | 0.541 ± 0.012 | 0.757 ± 0.031 | - | - |
| large | `solve` | f64 | 8 | `512x512,rhs=1` | - | 0.763 ± 0.006 | 0.609 ± 0.002 | 1.521 ± 0.015 | 2.196 ± 0.229 | - | - |
| large | `solve` | f64 | 8 | `512x512,rhs=16` | - | 0.876 ± 0.002 | 0.679 ± 0.002 | 1.629 ± 0.009 | 2.738 ± 0.052 | - | - |
| large | `solve` | f64 | 8 | `512x512,rhs=64` | - | 1.252 ± 0.008 | 0.965 ± 0.003 | 2.284 ± 0.260 | 2.687 ± 0.049 | - | - |
| large | `solve` | f64 | 8 | `64x64,rhs=1` | - | 0.025 ± 0.000 | 0.023 ± 0.000 | 0.035 ± 0.000 | 0.032 ± 0.000 | - | - |
| large | `solve` | f64 | 8 | `64x64,rhs=16` | - | 0.032 ± 0.000 | 0.026 ± 0.000 | 0.045 ± 0.000 | 0.073 ± 0.051 | - | - |
| large | `solve` | f64 | 8 | `64x64,rhs=64` | - | 0.056 ± 0.000 | 0.038 ± 0.000 | 0.051 ± 0.000 | 0.082 ± 0.002 | - | - |
| large | `svd` | f64 | 8 | `1024x1024` | - | 106.104 ± 0.617 | 96.944 ± 0.329 | 185.009 ± 0.580 | 292.407 ± 8.191 | - | - |
| large | `svd` | f64 | 8 | `128x128` | - | 1.825 ± 0.004 | 1.824 ± 0.005 | 1.870 ± 0.004 | 2.152 ± 0.985 | - | - |
| large | `svd` | f64 | 8 | `256x256` | - | 8.858 ± 0.059 | 8.911 ± 0.023 | 8.820 ± 0.038 | 9.847 ± 0.050 | - | - |
| large | `svd` | f64 | 8 | `512x512` | - | 21.345 ± 0.053 | 21.227 ± 0.027 | 41.310 ± 0.178 | 72.361 ± 0.968 | - | - |
| large | `svd` | f64 | 8 | `64x64` | - | 0.456 ± 0.001 | 0.461 ± 0.001 | 0.465 ± 0.001 | 0.556 ± 0.013 | - | - |
| small | `eigh` | f64 | 8 | `16x16` | - | 0.021 ± 0.000 | 0.021 ± 0.000 | 0.022 ± 0.000 | 0.030 ± 0.000 | - | - |
| small | `eigh` | f64 | 8 | `2x2` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `eigh` | f64 | 8 | `32x32` | - | 0.070 ± 0.000 | 0.069 ± 0.000 | 0.075 ± 0.000 | 0.084 ± 0.001 | - | - |
| small | `eigh` | f64 | 8 | `4x4` | - | 0.006 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `eigh` | f64 | 8 | `8x8` | - | 0.009 ± 0.000 | 0.009 ± 0.000 | 0.010 ± 0.000 | 0.013 ± 0.000 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 8 | `16x16` | - | 0.002 ± 0.000 | 0.006 ± 0.000 | 0.010 ± 0.000 | 0.097 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 8 | `2x2` | - | 0.002 ± 0.000 | 0.005 ± 0.000 | 0.009 ± 0.000 | 0.092 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 8 | `32x32` | - | 0.006 ± 0.000 | 0.009 ± 0.000 | 0.013 ± 0.000 | 0.097 ± 0.000 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 8 | `4x4` | - | 0.002 ± 0.000 | 0.005 ± 0.000 | 0.009 ± 0.000 | 0.094 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 8 | `8x8` | - | 0.002 ± 0.000 | 0.006 ± 0.000 | 0.010 ± 0.000 | 0.096 ± 0.001 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 8 | `16x16` | - | 0.065 ± 0.000 | 0.047 ± 0.000 | 0.104 ± 0.001 | 0.028 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 8 | `2x2` | - | 0.029 ± 0.000 | 0.019 ± 0.000 | 0.080 ± 0.001 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 8 | `32x32` | - | 0.177 ± 0.005 | 0.130 ± 0.002 | 0.172 ± 0.003 | 0.087 ± 0.002 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 8 | `4x4` | - | 0.032 ± 0.000 | 0.021 ± 0.000 | 0.083 ± 0.002 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 8 | `8x8` | - | 0.040 ± 0.000 | 0.027 ± 0.000 | 0.087 ± 0.002 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 8 | `16x16` | - | 0.043 ± 0.000 | 0.045 ± 0.000 | 0.089 ± 0.000 | 0.029 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 8 | `2x2` | - | 0.024 ± 0.000 | 0.017 ± 0.000 | 0.068 ± 0.000 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 8 | `32x32` | - | 0.105 ± 0.001 | 0.128 ± 0.001 | 0.150 ± 0.001 | 0.088 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 8 | `4x4` | - | 0.026 ± 0.000 | 0.019 ± 0.000 | 0.071 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 8 | `8x8` | - | 0.030 ± 0.000 | 0.025 ± 0.000 | 0.074 ± 0.001 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 8 | `16x16` | - | 0.083 ± 0.000 | 0.031 ± 0.000 | 0.149 ± 0.002 | 0.014 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 8 | `2x2` | - | 0.072 ± 0.000 | 0.024 ± 0.000 | 0.135 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 8 | `32x32` | - | 0.135 ± 0.001 | 0.058 ± 0.000 | 0.226 ± 0.003 | 0.034 ± 0.001 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 8 | `4x4` | - | 0.073 ± 0.000 | 0.025 ± 0.000 | 0.134 ± 0.002 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 8 | `8x8` | - | 0.077 ± 0.000 | 0.026 ± 0.000 | 0.136 ± 0.001 | 0.015 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 8 | `16x16` | - | 0.070 ± 0.000 | 0.030 ± 0.000 | 0.118 ± 0.001 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 8 | `2x2` | - | 0.062 ± 0.000 | 0.023 ± 0.000 | 0.108 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 8 | `32x32` | - | 0.119 ± 0.001 | 0.057 ± 0.000 | 0.148 ± 0.000 | 0.037 ± 0.001 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 8 | `4x4` | - | 0.062 ± 0.000 | 0.023 ± 0.000 | 0.109 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 8 | `8x8` | - | 0.065 ± 0.000 | 0.025 ± 0.000 | 0.110 ± 0.000 | 0.014 ± 0.000 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 8 | `16x16` | - | 0.019 ± 0.000 | 0.009 ± 0.000 | 0.031 ± 0.000 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 8 | `2x2` | - | 0.018 ± 0.000 | 0.008 ± 0.000 | 0.027 ± 0.000 | 0.008 ± 0.001 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 8 | `32x32` | - | 0.032 ± 0.001 | 0.020 ± 0.000 | 0.040 ± 0.019 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 8 | `4x4` | - | 0.018 ± 0.000 | 0.008 ± 0.000 | 0.029 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 8 | `8x8` | - | 0.018 ± 0.000 | 0.009 ± 0.000 | 0.029 ± 0.000 | 0.009 ± 0.001 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 8 | `16x16` | - | 0.082 ± 0.000 | 0.042 ± 0.000 | 0.107 ± 0.002 | 0.013 ± 0.001 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 8 | `2x2` | - | 0.067 ± 0.000 | 0.030 ± 0.000 | 0.095 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 8 | `32x32` | - | 0.158 ± 0.002 | 0.082 ± 0.001 | 0.141 ± 0.001 | 0.045 ± 0.007 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 8 | `4x4` | - | 0.068 ± 0.000 | 0.031 ± 0.000 | 0.096 ± 0.002 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 8 | `8x8` | - | 0.072 ± 0.000 | 0.034 ± 0.000 | 0.097 ± 0.001 | 0.014 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 8 | `16x16` | - | 0.071 ± 0.000 | 0.042 ± 0.000 | 0.111 ± 0.001 | 0.012 ± 0.001 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 8 | `2x2` | - | 0.060 ± 0.000 | 0.030 ± 0.000 | 0.098 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 8 | `32x32` | - | 0.131 ± 0.001 | 0.083 ± 0.002 | 0.157 ± 0.003 | 0.045 ± 0.001 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 8 | `4x4` | - | 0.062 ± 0.000 | 0.031 ± 0.000 | 0.100 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 8 | `8x8` | - | 0.066 ± 0.000 | 0.034 ± 0.000 | 0.101 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 8 | `16x16,rhs=1` | - | 0.027 ± 0.001 | 0.029 ± 0.000 | 0.046 ± 0.000 | 0.014 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 8 | `2x2,rhs=1` | - | 0.025 ± 0.000 | 0.023 ± 0.000 | 0.043 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 8 | `32x32,rhs=1` | - | 0.032 ± 0.001 | 0.039 ± 0.000 | 0.053 ± 0.000 | 0.015 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 8 | `4x4,rhs=1` | - | 0.025 ± 0.000 | 0.023 ± 0.000 | 0.044 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 8 | `8x8,rhs=1` | - | 0.026 ± 0.000 | 0.025 ± 0.000 | 0.045 ± 0.000 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 8 | `16x16,rhs=1` | - | 0.033 ± 0.000 | 0.019 ± 0.000 | 0.221 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 8 | `2x2,rhs=1` | - | 0.029 ± 0.000 | 0.016 ± 0.000 | 0.214 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 8 | `32x32,rhs=1` | - | 0.040 ± 0.000 | 0.025 ± 0.000 | 0.232 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 8 | `4x4,rhs=1` | - | 0.029 ± 0.000 | 0.015 ± 0.000 | 0.215 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 8 | `8x8,rhs=1` | - | 0.030 ± 0.000 | 0.017 ± 0.000 | 0.215 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 8 | `16x16,rhs=1` | - | 0.027 ± 0.000 | 0.019 ± 0.000 | 0.095 ± 0.001 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 8 | `2x2,rhs=1` | - | 0.025 ± 0.000 | 0.015 ± 0.000 | 0.090 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 8 | `32x32,rhs=1` | - | 0.032 ± 0.000 | 0.026 ± 0.000 | 0.108 ± 0.001 | 0.014 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 8 | `4x4,rhs=1` | - | 0.025 ± 0.000 | 0.016 ± 0.000 | 0.091 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 8 | `8x8,rhs=1` | - | 0.026 ± 0.000 | 0.017 ± 0.000 | 0.091 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 8 | `16x16` | - | 0.055 ± 0.001 | 0.059 ± 0.000 | 0.071 ± 0.000 | 0.047 ± 0.001 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 8 | `2x2` | - | 0.022 ± 0.000 | 0.014 ± 0.000 | 0.032 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 8 | `32x32` | - | 0.159 ± 0.002 | 0.202 ± 0.004 | 0.180 ± 0.001 | 0.136 ± 0.002 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 8 | `4x4` | - | 0.025 ± 0.000 | 0.017 ± 0.000 | 0.035 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 8 | `8x8` | - | 0.031 ± 0.000 | 0.027 ± 0.000 | 0.045 ± 0.000 | 0.015 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 8 | `16x16` | - | 0.090 ± 0.000 | 0.060 ± 0.000 | 0.173 ± 0.003 | 0.046 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 8 | `2x2` | - | 0.028 ± 0.000 | 0.014 ± 0.000 | 0.121 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 8 | `32x32` | - | 0.298 ± 0.002 | 0.202 ± 0.002 | 0.298 ± 0.003 | 0.133 ± 0.001 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 8 | `4x4` | - | 0.032 ± 0.000 | 0.018 ± 0.000 | 0.123 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 8 | `8x8` | - | 0.044 ± 0.000 | 0.027 ± 0.000 | 0.136 ± 0.002 | 0.015 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 8 | `16x16` | - | 0.053 ± 0.000 | 0.059 ± 0.000 | 0.117 ± 0.000 | 0.046 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 8 | `2x2` | - | 0.022 ± 0.000 | 0.014 ± 0.000 | 0.075 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 8 | `32x32` | - | 0.165 ± 0.005 | 0.201 ± 0.001 | 0.231 ± 0.003 | 0.135 ± 0.001 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 8 | `4x4` | - | 0.024 ± 0.000 | 0.017 ± 0.000 | 0.079 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 8 | `8x8` | - | 0.030 ± 0.000 | 0.027 ± 0.000 | 0.089 ± 0.001 | 0.015 ± 0.000 | - | - |
| small | `matmul` | f64 | 8 | `16x16` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `matmul` | f64 | 8 | `2x2` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.005 ± 0.000 | - | - |
| small | `matmul` | f64 | 8 | `32x32` | - | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.005 ± 0.000 | 0.008 ± 0.001 | - | - |
| small | `matmul` | f64 | 8 | `4x4` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `matmul` | f64 | 8 | `64x64` | - | 0.007 ± 0.000 | 0.008 ± 0.000 | 0.014 ± 0.000 | 0.022 ± 0.002 | - | - |
| small | `matmul` | f64 | 8 | `8x8` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `qr` | f64 | 8 | `16x16` | - | 0.009 ± 0.000 | 0.008 ± 0.000 | 0.010 ± 0.000 | 0.013 ± 0.000 | - | - |
| small | `qr` | f64 | 8 | `2x2` | - | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `qr` | f64 | 8 | `32x32` | - | 0.019 ± 0.000 | 0.018 ± 0.000 | 0.023 ± 0.000 | 0.023 ± 0.001 | - | - |
| small | `qr` | f64 | 8 | `4x4` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.008 ± 0.000 | - | - |
| small | `qr` | f64 | 8 | `8x8` | - | 0.006 ± 0.000 | 0.005 ± 0.000 | 0.006 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `solve` | f64 | 8 | `16x16,rhs=1` | - | 0.007 ± 0.000 | 0.006 ± 0.000 | 0.013 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `solve` | f64 | 8 | `16x16,rhs=4` | - | 0.007 ± 0.000 | 0.006 ± 0.000 | 0.013 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `solve` | f64 | 8 | `2x2,rhs=1` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.011 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `solve` | f64 | 8 | `2x2,rhs=4` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.011 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `solve` | f64 | 8 | `32x32,rhs=1` | - | 0.010 ± 0.000 | 0.009 ± 0.000 | 0.018 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `solve` | f64 | 8 | `32x32,rhs=4` | - | 0.010 ± 0.000 | 0.009 ± 0.000 | 0.020 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `solve` | f64 | 8 | `4x4,rhs=1` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.011 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `solve` | f64 | 8 | `4x4,rhs=4` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.011 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `solve` | f64 | 8 | `8x8,rhs=1` | - | 0.006 ± 0.000 | 0.005 ± 0.000 | 0.011 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `solve` | f64 | 8 | `8x8,rhs=4` | - | 0.006 ± 0.000 | 0.005 ± 0.000 | 0.012 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `svd` | f64 | 8 | `16x16` | - | 0.035 ± 0.000 | 0.035 ± 0.000 | 0.044 ± 0.000 | 0.048 ± 0.000 | - | - |
| small | `svd` | f64 | 8 | `2x2` | - | 0.006 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.010 ± 0.000 | - | - |
| small | `svd` | f64 | 8 | `32x32` | - | 0.129 ± 0.000 | 0.129 ± 0.000 | 0.147 ± 0.000 | 0.135 ± 0.023 | - | - |
| small | `svd` | f64 | 8 | `4x4` | - | 0.007 ± 0.000 | 0.007 ± 0.000 | 0.009 ± 0.000 | 0.012 ± 0.000 | - | - |
| small | `svd` | f64 | 8 | `8x8` | - | 0.013 ± 0.000 | 0.013 ± 0.000 | 0.017 ± 0.000 | 0.019 ± 0.000 | - | - |

### Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`16x16xbatch1024 (native batch layout)`): `tenferro-eager` is 23.4x faster than the slowest successful cell (`jax-cpu`, 0.823 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`16x16xbatch1024 (native batch layout)`): `tenferro-trace` is 22.0x faster than the slowest successful cell (`jax-cpu`, 0.823 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`16x16xbatch16 (native batch layout)`): `tenferro-eager` is 15.1x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`16x16xbatch16 (native batch layout)`): `tenferro-trace` is 13.3x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`16x16xbatch256 (native batch layout)`): `tenferro-eager` is 12.0x faster than the slowest successful cell (`jax-cpu`, 0.163 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`16x16xbatch256 (native batch layout)`): `tenferro-trace` is 11.5x faster than the slowest successful cell (`jax-cpu`, 0.163 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`16x16xbatch64 (native batch layout)`): `tenferro-eager` is 12.9x faster than the slowest successful cell (`jax-cpu`, 0.102 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`16x16xbatch64 (native batch layout)`): `tenferro-trace` is 11.6x faster than the slowest successful cell (`jax-cpu`, 0.102 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`2x2xbatch1024 (native batch layout)`): `tenferro-eager` is 27.5x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`2x2xbatch1024 (native batch layout)`): `tenferro-trace` is 24.1x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`2x2xbatch16 (native batch layout)`): `tenferro-eager` is 46.8x faster than the slowest successful cell (`jax-cpu`, 0.094 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`2x2xbatch16 (native batch layout)`): `tenferro-trace` is 32.8x faster than the slowest successful cell (`jax-cpu`, 0.094 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`2x2xbatch256 (native batch layout)`): `tenferro-eager` is 40.0x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`2x2xbatch256 (native batch layout)`): `tenferro-trace` is 30.7x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`2x2xbatch64 (native batch layout)`): `tenferro-eager` is 44.2x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`2x2xbatch64 (native batch layout)`): `tenferro-trace` is 32.3x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`4x4xbatch1024 (native batch layout)`): `tenferro-eager` is 21.3x faster than the slowest successful cell (`jax-cpu`, 0.182 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`4x4xbatch1024 (native batch layout)`): `tenferro-trace` is 19.8x faster than the slowest successful cell (`jax-cpu`, 0.182 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`4x4xbatch16 (native batch layout)`): `tenferro-eager` is 40.9x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`4x4xbatch16 (native batch layout)`): `tenferro-trace` is 30.5x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`4x4xbatch256 (native batch layout)`): `tenferro-eager` is 14.5x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`4x4xbatch256 (native batch layout)`): `tenferro-trace` is 13.7x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`4x4xbatch64 (native batch layout)`): `tenferro-eager` is 29.6x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`4x4xbatch64 (native batch layout)`): `tenferro-trace` is 24.0x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`8x8xbatch1024 (native batch layout)`): `tenferro-eager` is 14.7x faster than the slowest successful cell (`jax-cpu`, 0.296 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`8x8xbatch1024 (native batch layout)`): `tenferro-trace` is 14.5x faster than the slowest successful cell (`jax-cpu`, 0.296 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`8x8xbatch16 (native batch layout)`): `tenferro-eager` is 25.0x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`8x8xbatch16 (native batch layout)`): `tenferro-trace` is 20.8x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`8x8xbatch256 (native batch layout)`): `tenferro-eager` is 10.6x faster than the slowest successful cell (`jax-cpu`, 0.103 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`8x8xbatch64 (native batch layout)`): `tenferro-eager` is 13.3x faster than the slowest successful cell (`jax-cpu`, 0.098 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`8x8xbatch64 (native batch layout)`): `tenferro-trace` is 11.9x faster than the slowest successful cell (`jax-cpu`, 0.098 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_svd` (f64, threads=8, shape=`8x8xbatch1024 (native batch layout)`): `tenferro-eager` is 10.7x faster than the slowest successful cell (`pytorch-cpu`, 12.224 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_svd` (f64, threads=8, shape=`8x8xbatch1024 (native batch layout)`): `tenferro-trace` is 10.7x faster than the slowest successful cell (`pytorch-cpu`, 12.224 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_svd` (f64, threads=8, shape=`8x8xbatch256 (native batch layout)`): `tenferro-eager` is 10.4x faster than the slowest successful cell (`pytorch-cpu`, 3.059 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_svd` (f64, threads=8, shape=`8x8xbatch256 (native batch layout)`): `tenferro-trace` is 10.4x faster than the slowest successful cell (`pytorch-cpu`, 3.059 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=8, shape=`16x16xbatch1024 (native batch layout)`): `tenferro-eager` is 25.6x faster than the slowest successful cell (`pytorch-cpu`, 5.936 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=8, shape=`16x16xbatch1024 (native batch layout)`): `tenferro-trace` is 44.4x faster than the slowest successful cell (`pytorch-cpu`, 5.936 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=8, shape=`16x16xbatch256 (native batch layout)`): `tenferro-eager` is 18.2x faster than the slowest successful cell (`pytorch-cpu`, 1.624 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=8, shape=`16x16xbatch256 (native batch layout)`): `tenferro-trace` is 29.7x faster than the slowest successful cell (`pytorch-cpu`, 1.624 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=8, shape=`16x16xbatch64 (native batch layout)`): `tenferro-trace` is 15.1x faster than the slowest successful cell (`pytorch-cpu`, 0.451 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=8, shape=`4x4xbatch1024 (native batch layout)`): `tenferro-eager` is 10.4x faster than the slowest successful cell (`jax-cpu`, 0.534 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=8, shape=`4x4xbatch1024 (native batch layout)`): `tenferro-trace` is 16.9x faster than the slowest successful cell (`jax-cpu`, 0.534 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=8, shape=`8x8xbatch1024 (native batch layout)`): `tenferro-eager` is 42.5x faster than the slowest successful cell (`pytorch-cpu`, 4.684 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=8, shape=`8x8xbatch1024 (native batch layout)`): `tenferro-trace` is 61.0x faster than the slowest successful cell (`pytorch-cpu`, 4.684 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=8, shape=`8x8xbatch256 (native batch layout)`): `tenferro-eager` is 23.2x faster than the slowest successful cell (`pytorch-cpu`, 1.233 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=8, shape=`8x8xbatch256 (native batch layout)`): `tenferro-trace` is 35.4x faster than the slowest successful cell (`pytorch-cpu`, 1.233 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=8, shape=`8x8xbatch64 (native batch layout)`): `tenferro-trace` is 13.6x faster than the slowest successful cell (`pytorch-cpu`, 0.355 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=8, shape=`16x16`): `tenferro-eager` is 40.4x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=8, shape=`16x16`): `tenferro-trace` is 16.6x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=8, shape=`2x2`): `tenferro-eager` is 43.2x faster than the slowest successful cell (`jax-cpu`, 0.092 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=8, shape=`2x2`): `tenferro-trace` is 16.8x faster than the slowest successful cell (`jax-cpu`, 0.092 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=8, shape=`32x32`): `tenferro-eager` is 16.0x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=8, shape=`32x32`): `tenferro-trace` is 10.3x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=8, shape=`4x4`): `tenferro-eager` is 44.9x faster than the slowest successful cell (`jax-cpu`, 0.094 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=8, shape=`4x4`): `tenferro-trace` is 17.2x faster than the slowest successful cell (`jax-cpu`, 0.094 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=8, shape=`8x8`): `tenferro-eager` is 43.2x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=8, shape=`8x8`): `tenferro-trace` is 17.1x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_eigh_jvp` (f64, threads=8, shape=`2x2`): `jax-cpu` is 10.0x faster than the slowest successful cell (`pytorch-cpu`, 0.080 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=8, shape=`16x16`): `jax-cpu` is 10.7x faster than the slowest successful cell (`pytorch-cpu`, 0.149 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=8, shape=`2x2`): `jax-cpu` is 14.6x faster than the slowest successful cell (`pytorch-cpu`, 0.135 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=8, shape=`4x4`): `jax-cpu` is 13.4x faster than the slowest successful cell (`pytorch-cpu`, 0.134 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=8, shape=`2x2`): `jax-cpu` is 11.9x faster than the slowest successful cell (`pytorch-cpu`, 0.108 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=8, shape=`4x4`): `jax-cpu` is 10.8x faster than the slowest successful cell (`pytorch-cpu`, 0.109 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=8, shape=`2x2`): `jax-cpu` is 10.7x faster than the slowest successful cell (`pytorch-cpu`, 0.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=8, shape=`2x2`): `jax-cpu` is 11.5x faster than the slowest successful cell (`pytorch-cpu`, 0.098 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=8, shape=`4x4`): `jax-cpu` is 10.2x faster than the slowest successful cell (`pytorch-cpu`, 0.100 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=8, shape=`16x16,rhs=1`): `jax-cpu` is 18.5x faster than the slowest successful cell (`pytorch-cpu`, 0.221 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=8, shape=`16x16,rhs=1`): `tenferro-trace` is 11.8x faster than the slowest successful cell (`pytorch-cpu`, 0.221 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=8, shape=`2x2,rhs=1`): `jax-cpu` is 23.7x faster than the slowest successful cell (`pytorch-cpu`, 0.214 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=8, shape=`2x2,rhs=1`): `tenferro-trace` is 13.8x faster than the slowest successful cell (`pytorch-cpu`, 0.214 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=8, shape=`32x32,rhs=1`): `jax-cpu` is 18.7x faster than the slowest successful cell (`pytorch-cpu`, 0.232 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=8, shape=`4x4,rhs=1`): `jax-cpu` is 23.5x faster than the slowest successful cell (`pytorch-cpu`, 0.215 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=8, shape=`4x4,rhs=1`): `tenferro-trace` is 14.1x faster than the slowest successful cell (`pytorch-cpu`, 0.215 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=8, shape=`8x8,rhs=1`): `jax-cpu` is 21.9x faster than the slowest successful cell (`pytorch-cpu`, 0.215 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=8, shape=`8x8,rhs=1`): `tenferro-trace` is 13.0x faster than the slowest successful cell (`pytorch-cpu`, 0.215 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_jvp` (f64, threads=8, shape=`2x2`): `jax-cpu` is 13.4x faster than the slowest successful cell (`pytorch-cpu`, 0.121 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_jvp` (f64, threads=8, shape=`4x4`): `jax-cpu` is 10.5x faster than the slowest successful cell (`pytorch-cpu`, 0.123 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

### Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

No cell exceeded the conservative physical bound by more than 10x.
