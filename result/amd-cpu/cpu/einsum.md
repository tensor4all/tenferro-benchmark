# CPU Einsum Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`
- Benchmark commit: `465f0068bf3c6d5e659a7b5915639053cebb6cca`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261225_175224/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261225_175224/run.yaml`
- Timestamp: `2026-12-25T17:52:24.446812+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261225_175224`.

- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

### CPU Information

- Model: `AMD EPYC 9V45 96-Core Processor`
- Vendor: `AuthenticAMD`
- Logical CPUs: `4`
- Sockets: `1`
- Cores per socket: `2`
- Threads per core: `2`
- NUMA nodes: `1`
- Transparent huge pages: `madvise (always [madvise] never)`
- Transparent huge page defrag: `madvise (always defer defer+madvise [madvise] never)`
- Python platform: `Linux-7.0.0-1024-azure-x86_64-with-glibc2.39`
- L3 domains (shared CPUs): `0-3`
- Container: `devcontainer`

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
  - linked BLAS/LAPACK libs: `/workspaces/tenferro-benchmark/.venv/lib/python3.12/site-packages/torch/lib/libgomp.so.1`
- JAX: dot backend `xla_cpu`, version `0.10.1`, jaxlib `0.10.1`, default backend `cpu`, LAPACK provider `none_detected`

### Julia / OMEinsum.jl Backend

- Julia: version `1.13.5`, OMEinsum.jl `0.9.4`, BLAS provider `LBTConfig([ILP64] libopenblas64_.so)`, probe threads `1`

- `omeinsum-jl` (mode `omeinsum_path` in the log/report) always
  executes the instance's precomputed `opt_flops`/`opt_size` path via
  `OMEinsum.DynamicEinCode` pairwise contractions; OMEinsum's own
  contraction-order optimizer is never invoked, so the comparison
  against tenferro/PyTorch/JAX (which also use the precomputed path)
  stays fair.
- `JULIA_NUM_THREADS` also pins `LinearAlgebra.BLAS.set_num_threads`,
  matching the BLAS thread pinning used by the other CPU backends.
- Julia is column-major like tenferro-rs, so the einsum runner uses
  `format_string_colmajor` / `shapes_colmajor` directly with no
  PyTorch/JAX-style layout reconstruction.
- OMEinsum dispatches its pairwise contractions to Julia's own BLAS
  (libblastrampoline, OpenBLAS by default; the provider that ran is
  reported above). When that differs from the provider tenferro-rs and
  PyTorch link against, matmul-shaped rows partly compare BLAS
  implementations rather than einsum-runtime overhead; read them
  together with the recorded providers. `docs/einsum-suite.md` records
  the measured OMEinsum-over-its-own-BLAS overhead.


Logs:

- `data/results/amd-cpu/cpu/einsum/20261225_175224/jax_cpu_t1_20261225_175224.log`
- `data/results/amd-cpu/cpu/einsum/20261225_175224/julia_omeinsum_t1_20261225_175224.log`
- `data/results/amd-cpu/cpu/einsum/20261225_175224/pytorch_cpu_t1_20261225_175224.log`
- `data/results/amd-cpu/cpu/einsum/20261225_175224/tenferro_eager_t1_20261225_175224.log`
- `data/results/amd-cpu/cpu/einsum/20261225_175224/tenferro_trace_t1_20261225_175224.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.366 ± 0.012 | **1.338 ± 0.020** | 3.187 ± 0.023 | 2.954 ± 0.055 | 6.782 ± 3.109 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.179 ± 0.002 | **0.171 ± 0.002** | 0.473 ± 0.011 | 0.511 ± 0.016 | 0.377 ± 0.873 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.555 ± 0.012 | 0.536 ± 0.013 | **0.101 ± 0.001** | 0.300 ± 0.019 | 2.802 ± 2.669 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.746 ± 0.012 | 0.511 ± 0.009 | **0.102 ± 0.010** | 0.317 ± 0.015 | 3.890 ± 5.365 |
| bin_elementwise_mul_2048x2048 | **1.417 ± 0.055** | 1.460 ± 0.112 | 13.432 ± 0.284 | 16.384 ± 0.970 | 14.734 ± 4.805 |
| bin_elementwise_mul_512x512 | 0.066 ± 0.002 | **0.061 ± 0.001** | 0.088 ± 0.011 | 0.205 ± 0.025 | 0.074 ± 0.037 |
| bin_matmul_1024 | **20.531 ± 0.379** | 20.958 ± 0.361 | 49.514 ± 0.408 | 44.773 ± 0.803 | 43.166 ± 2.949 |
| bin_matmul_256 | 0.330 ± 0.012 | **0.323 ± 0.010** | 1.002 ± 0.032 | 0.780 ± 0.017 | 0.641 ± 0.018 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.006 ± 0.000 | **0.004 ± 0.000** | 0.016 ± 0.001 | 0.091 ± 0.009 | 0.008 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.017 ± 0.000 | **0.015 ± 0.000** | 0.077 ± 0.003 | 0.145 ± 0.023 | 0.060 ± 0.014 |
| bin_omeinsum_matmul_10x10 | 0.007 ± 0.000 | **0.005 ± 0.000** | 0.016 ± 0.000 | 0.059 ± 0.010 | 0.014 ± 0.001 |
| bin_outer_product_4096 | 51.246 ± 1.551 | 52.370 ± 1.576 | **44.861 ± 1.146** | 48.870 ± 1.121 | 260.131 ± 56.380 |
| bin_permuted_r4_abcd_dbef_acef_d32 | **21.702 ± 0.252** | 21.958 ± 0.498 | 50.489 ± 0.451 | 45.449 ± 0.357 | 40.546 ± 6.877 |
| gm_queen5_5_3.wcsp | 5174.345 ± 111.665 | **4716.059 ± 121.072** | 5594.156 ± 102.853 | 4776.009 ± 105.656 | 8136.310 ± 308.868 |
| lm_batch_likelihood_brackets_4_4d | 14.940 ± 0.364 | 21.095 ± 0.471 | 20.373 ± 0.332 | **10.662 ± 0.390** | 18.215 ± 14.793 |
| lm_batch_likelihood_sentence_3_12d | **29.824 ± 0.862** | 76.697 ± 1.608 | 86.754 ± 1.052 | 77.121 ± 1.670 | 53.021 ± 8.970 |
| lm_batch_likelihood_sentence_4_4d | 17.007 ± 0.322 | 22.941 ± 0.275 | 22.864 ± 0.404 | **12.412 ± 0.447** | 17.958 ± 5.166 |
| nary_matmul_chain_64 | 0.019 ± 0.001 | **0.017 ± 0.001** | 0.045 ± 0.001 | 0.095 ± 0.008 | 0.037 ± 0.026 |
| str_matrix_chain_multiplication_100 | **5.146 ± 0.052** | 5.251 ± 0.034 | 12.102 ± 0.096 | 11.078 ± 0.133 | 11.956 ± 0.465 |
| str_mps_varying_inner_product_200 | **7.923 ± 0.112** | 9.824 ± 0.306 | 17.821 ± 0.368 | 18.160 ± 0.610 | 20.519 ± 5.172 |
| str_nw_mera_closed_120 | **741.124 ± 16.234** | 771.583 ± 19.141 | 1668.843 ± 30.137 | 1785.325 ± 44.200 | 1355.320 ± 32.492 |
| str_nw_mera_open_26 | **602.703 ± 8.682** | 953.068 ± 14.055 | 1046.261 ± 38.685 | 1503.158 ± 32.126 | 1259.017 ± 49.008 |
| tensornetwork_permutation_focus_step409_316 | **221.056 ± 4.512** | 359.038 ± 12.088 | 676.600 ± 14.681 | 577.048 ± 116.225 | 408.385 ± 55.884 |
| tensornetwork_permutation_light_415 | **215.290 ± 2.452** | 277.582 ± 6.429 | 640.690 ± 13.117 | 637.965 ± 44.435 | 396.845 ± 8.376 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.366 ± 0.012 | **1.338 ± 0.020** | 3.187 ± 0.023 | 2.954 ± 0.055 | 6.782 ± 3.109 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.179 ± 0.002 | **0.171 ± 0.002** | 0.473 ± 0.011 | 0.511 ± 0.016 | 0.377 ± 0.873 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.555 ± 0.012 | 0.536 ± 0.013 | **0.101 ± 0.001** | 0.300 ± 0.019 | 2.802 ± 2.669 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.746 ± 0.012 | 0.511 ± 0.009 | **0.102 ± 0.010** | 0.317 ± 0.015 | 3.890 ± 5.365 |
| bin_elementwise_mul_2048x2048 | **1.417 ± 0.055** | 1.460 ± 0.112 | 13.432 ± 0.284 | 16.384 ± 0.970 | 14.734 ± 4.805 |
| bin_elementwise_mul_512x512 | 0.066 ± 0.002 | **0.061 ± 0.001** | 0.088 ± 0.011 | 0.205 ± 0.025 | 0.074 ± 0.037 |
| bin_matmul_1024 | **20.531 ± 0.379** | 20.958 ± 0.361 | 49.514 ± 0.408 | 44.773 ± 0.803 | 43.166 ± 2.949 |
| bin_matmul_256 | 0.330 ± 0.012 | **0.323 ± 0.010** | 1.002 ± 0.032 | 0.780 ± 0.017 | 0.641 ± 0.018 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.006 ± 0.000 | **0.004 ± 0.000** | 0.016 ± 0.001 | 0.091 ± 0.009 | 0.008 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.017 ± 0.000 | **0.015 ± 0.000** | 0.077 ± 0.003 | 0.145 ± 0.023 | 0.060 ± 0.014 |
| bin_omeinsum_matmul_10x10 | 0.007 ± 0.000 | **0.005 ± 0.000** | 0.016 ± 0.000 | 0.059 ± 0.010 | 0.014 ± 0.001 |
| bin_outer_product_4096 | 51.246 ± 1.551 | 52.370 ± 1.576 | **44.861 ± 1.146** | 48.870 ± 1.121 | 260.131 ± 56.380 |
| bin_permuted_r4_abcd_dbef_acef_d32 | **21.702 ± 0.252** | 21.958 ± 0.498 | 50.489 ± 0.451 | 45.449 ± 0.357 | 40.546 ± 6.877 |
| gm_queen5_5_3.wcsp | **1530.574 ± 22.155** | 1790.685 ± 20.719 | 2142.365 ± 70.742 | 1811.974 ± 57.322 | 2917.426 ± 37.067 |
| lm_batch_likelihood_brackets_4_4d | 16.369 ± 0.458 | 21.301 ± 0.257 | 21.285 ± 0.568 | **11.799 ± 0.306** | 20.127 ± 12.610 |
| lm_batch_likelihood_sentence_3_12d | **34.815 ± 2.561** | 81.705 ± 1.569 | 85.278 ± 2.264 | 75.755 ± 1.740 | 62.576 ± 43.206 |
| lm_batch_likelihood_sentence_4_4d | 15.244 ± 0.258 | 23.021 ± 0.536 | 22.894 ± 0.623 | **11.473 ± 0.320** | 20.210 ± 12.935 |
| nary_matmul_chain_64 | 0.019 ± 0.001 | **0.017 ± 0.001** | 0.045 ± 0.001 | 0.095 ± 0.008 | 0.037 ± 0.026 |
| str_matrix_chain_multiplication_100 | **5.664 ± 0.093** | 5.795 ± 0.108 | 12.071 ± 0.298 | 11.219 ± 0.104 | 12.308 ± 0.658 |
| str_mps_varying_inner_product_200 | **11.107 ± 0.499** | 11.593 ± 0.128 | 15.414 ± 0.213 | 15.505 ± 0.763 | 18.898 ± 1.418 |
| str_nw_mera_closed_120 | 697.977 ± 13.466 | **645.616 ± 13.339** | 1292.274 ± 31.092 | 1399.929 ± 33.899 | 1065.211 ± 53.903 |
| str_nw_mera_open_26 | **635.911 ± 15.240** | 933.220 ± 16.936 | 1031.868 ± 19.642 | 1486.962 ± 66.560 | 1227.828 ± 70.439 |
| tensornetwork_permutation_focus_step409_316 | **221.056 ± 4.512** | 359.038 ± 12.088 | 676.600 ± 14.681 | 577.048 ± 116.225 | 408.385 ± 55.884 |
| tensornetwork_permutation_light_415 | **215.290 ± 2.452** | 277.582 ± 6.429 | 640.690 ± 13.117 | 637.965 ± 44.435 | 396.845 ± 8.376 |

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261225_182430/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261225_182430/run.yaml`
- Timestamp: `2026-12-25T18:24:30.269949+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261225_182430`.

- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

### CPU Information

- Model: `AMD EPYC 9V45 96-Core Processor`
- Vendor: `AuthenticAMD`
- Logical CPUs: `4`
- Sockets: `1`
- Cores per socket: `2`
- Threads per core: `2`
- NUMA nodes: `1`
- Transparent huge pages: `madvise (always [madvise] never)`
- Transparent huge page defrag: `madvise (always defer defer+madvise [madvise] never)`
- Python platform: `Linux-7.0.0-1024-azure-x86_64-with-glibc2.39`
- L3 domains (shared CPUs): `0-3`
- Container: `devcontainer`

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
  - linked BLAS/LAPACK libs: `/workspaces/tenferro-benchmark/.venv/lib/python3.12/site-packages/torch/lib/libgomp.so.1`
- JAX: dot backend `xla_cpu`, version `0.10.1`, jaxlib `0.10.1`, default backend `cpu`, LAPACK provider `none_detected`

### Julia / OMEinsum.jl Backend

- Julia: version `1.13.5`, OMEinsum.jl `0.9.4`, BLAS provider `LBTConfig([ILP64] libopenblas64_.so)`, probe threads `4`

- `omeinsum-jl` (mode `omeinsum_path` in the log/report) always
  executes the instance's precomputed `opt_flops`/`opt_size` path via
  `OMEinsum.DynamicEinCode` pairwise contractions; OMEinsum's own
  contraction-order optimizer is never invoked, so the comparison
  against tenferro/PyTorch/JAX (which also use the precomputed path)
  stays fair.
- `JULIA_NUM_THREADS` also pins `LinearAlgebra.BLAS.set_num_threads`,
  matching the BLAS thread pinning used by the other CPU backends.
- Julia is column-major like tenferro-rs, so the einsum runner uses
  `format_string_colmajor` / `shapes_colmajor` directly with no
  PyTorch/JAX-style layout reconstruction.
- OMEinsum dispatches its pairwise contractions to Julia's own BLAS
  (libblastrampoline, OpenBLAS by default; the provider that ran is
  reported above). When that differs from the provider tenferro-rs and
  PyTorch link against, matmul-shaped rows partly compare BLAS
  implementations rather than einsum-runtime overhead; read them
  together with the recorded providers. `docs/einsum-suite.md` records
  the measured OMEinsum-over-its-own-BLAS overhead.


Logs:

- `data/results/amd-cpu/cpu/einsum/20261225_182430/jax_cpu_t4_20261225_182430.log`
- `data/results/amd-cpu/cpu/einsum/20261225_182430/julia_omeinsum_t4_20261225_182430.log`
- `data/results/amd-cpu/cpu/einsum/20261225_182430/pytorch_cpu_t4_20261225_182430.log`
- `data/results/amd-cpu/cpu/einsum/20261225_182430/tenferro_eager_t4_20261225_182430.log`
- `data/results/amd-cpu/cpu/einsum/20261225_182430/tenferro_trace_t4_20261225_182430.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 0.749 ± 0.016 | **0.711 ± 0.011** | 1.643 ± 2.806 | 1.906 ± 0.479 | 9.294 ± 4.552 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.128 ± 0.002 | **0.118 ± 0.002** | 0.259 ± 0.002 | 0.533 ± 0.015 | 0.485 ± 1.587 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.261 ± 0.013 | 0.243 ± 0.012 | **0.083 ± 0.005** | 0.249 ± 0.014 | 2.946 ± 1.539 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.213 ± 0.006 | 0.249 ± 0.004 | **0.078 ± 0.004** | 0.247 ± 0.024 | 5.135 ± 5.377 |
| bin_elementwise_mul_2048x2048 | 0.602 ± 0.020 | **0.588 ± 0.023** | 4.761 ± 0.284 | 8.613 ± 0.325 | 16.023 ± 0.754 |
| bin_elementwise_mul_512x512 | 0.056 ± 0.002 | **0.051 ± 0.001** | 0.074 ± 0.013 | 0.186 ± 0.027 | 0.093 ± 0.690 |
| bin_matmul_1024 | 11.911 ± 0.275 | **11.333 ± 0.094** | 30.578 ± 0.286 | 22.743 ± 0.812 | 36.478 ± 11.570 |
| bin_matmul_256 | 0.185 ± 0.010 | **0.169 ± 0.001** | 0.700 ± 0.007 | 0.511 ± 0.035 | 0.517 ± 0.016 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.009 ± 0.000 | **0.006 ± 0.000** | 0.025 ± 0.001 | 0.096 ± 0.013 | 0.014 ± 0.006 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.030 ± 0.000 | **0.026 ± 0.001** | 0.119 ± 0.003 | 0.162 ± 0.026 | 0.039 ± 0.020 |
| bin_omeinsum_matmul_10x10 | 0.019 ± 0.000 | **0.014 ± 0.000** | 0.024 ± 0.005 | 0.080 ± 0.008 | 0.016 ± 0.002 |
| bin_outer_product_4096 | 16.186 ± 0.453 | 16.041 ± 0.310 | **14.409 ± 0.373** | 24.760 ± 0.377 | 251.419 ± 37.475 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 11.557 ± 0.281 | **10.445 ± 0.231** | 26.530 ± 0.307 | 23.771 ± 1.118 | 25.973 ± 12.634 |
| gm_queen5_5_3.wcsp | 2646.231 ± 86.731 | 2834.728 ± 58.723 | **2529.806 ± 41.446** | 3153.597 ± 55.143 | 8044.204 ± 150.879 |
| lm_batch_likelihood_brackets_4_4d | **8.642 ± 0.200** | 12.820 ± 0.284 | 10.235 ± 0.110 | 16.816 ± 1.752 | 49.732 ± 41.996 |
| lm_batch_likelihood_sentence_3_12d | **14.160 ± 0.319** | 31.137 ± 1.677 | 48.386 ± 1.369 | 31.232 ± 7.159 | 94.159 ± 52.602 |
| lm_batch_likelihood_sentence_4_4d | **9.866 ± 0.349** | 13.524 ± 0.351 | 11.422 ± 0.207 | 16.376 ± 2.140 | 31.962 ± 21.354 |
| nary_matmul_chain_64 | **0.028 ± 0.001** | 0.030 ± 0.000 | 0.049 ± 0.001 | 0.088 ± 0.005 | 0.048 ± 0.004 |
| str_matrix_chain_multiplication_100 | **2.840 ± 0.056** | 4.093 ± 0.085 | 7.233 ± 0.154 | 10.476 ± 0.323 | 10.840 ± 2.900 |
| str_mps_varying_inner_product_200 | **6.728 ± 0.203** | 10.038 ± 0.220 | 16.287 ± 0.232 | 20.652 ± 0.727 | 21.412 ± 3.579 |
| str_nw_mera_closed_120 | **369.808 ± 14.715** | 392.447 ± 16.224 | 797.030 ± 8.035 | 847.603 ± 42.187 | 987.378 ± 68.738 |
| str_nw_mera_open_26 | **364.810 ± 6.231** | 430.841 ± 11.000 | 504.321 ± 10.540 | 693.723 ± 20.440 | 1105.118 ± 39.917 |
| tensornetwork_permutation_focus_step409_316 | **130.378 ± 2.358** | 146.732 ± 2.347 | 303.025 ± 9.149 | 314.617 ± 8.285 | 512.539 ± 40.299 |
| tensornetwork_permutation_light_415 | 147.664 ± 1.697 | **106.293 ± 2.166** | 297.708 ± 6.901 | 328.396 ± 18.910 | 491.266 ± 62.531 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 0.749 ± 0.016 | **0.711 ± 0.011** | 1.643 ± 2.806 | 1.906 ± 0.479 | 9.294 ± 4.552 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.128 ± 0.002 | **0.118 ± 0.002** | 0.259 ± 0.002 | 0.533 ± 0.015 | 0.485 ± 1.587 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.261 ± 0.013 | 0.243 ± 0.012 | **0.083 ± 0.005** | 0.249 ± 0.014 | 2.946 ± 1.539 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.213 ± 0.006 | 0.249 ± 0.004 | **0.078 ± 0.004** | 0.247 ± 0.024 | 5.135 ± 5.377 |
| bin_elementwise_mul_2048x2048 | 0.602 ± 0.020 | **0.588 ± 0.023** | 4.761 ± 0.284 | 8.613 ± 0.325 | 16.023 ± 0.754 |
| bin_elementwise_mul_512x512 | 0.056 ± 0.002 | **0.051 ± 0.001** | 0.074 ± 0.013 | 0.186 ± 0.027 | 0.093 ± 0.690 |
| bin_matmul_1024 | 11.911 ± 0.275 | **11.333 ± 0.094** | 30.578 ± 0.286 | 22.743 ± 0.812 | 36.478 ± 11.570 |
| bin_matmul_256 | 0.185 ± 0.010 | **0.169 ± 0.001** | 0.700 ± 0.007 | 0.511 ± 0.035 | 0.517 ± 0.016 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.009 ± 0.000 | **0.006 ± 0.000** | 0.025 ± 0.001 | 0.096 ± 0.013 | 0.014 ± 0.006 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.030 ± 0.000 | **0.026 ± 0.001** | 0.119 ± 0.003 | 0.162 ± 0.026 | 0.039 ± 0.020 |
| bin_omeinsum_matmul_10x10 | 0.019 ± 0.000 | **0.014 ± 0.000** | 0.024 ± 0.005 | 0.080 ± 0.008 | 0.016 ± 0.002 |
| bin_outer_product_4096 | 16.186 ± 0.453 | 16.041 ± 0.310 | **14.409 ± 0.373** | 24.760 ± 0.377 | 251.419 ± 37.475 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 11.557 ± 0.281 | **10.445 ± 0.231** | 26.530 ± 0.307 | 23.771 ± 1.118 | 25.973 ± 12.634 |
| gm_queen5_5_3.wcsp | **705.125 ± 20.571** | 762.087 ± 34.294 | 1030.305 ± 20.741 | 1251.063 ± 30.437 | 2790.299 ± 56.075 |
| lm_batch_likelihood_brackets_4_4d | **9.653 ± 0.123** | 12.662 ± 0.263 | 11.351 ± 0.318 | 16.071 ± 0.573 | 33.038 ± 8.167 |
| lm_batch_likelihood_sentence_3_12d | **17.272 ± 0.756** | 39.882 ± 1.079 | 26.476 ± 0.575 | 35.853 ± 5.218 | 81.057 ± 51.555 |
| lm_batch_likelihood_sentence_4_4d | **8.983 ± 0.138** | 13.346 ± 0.181 | 12.247 ± 0.258 | 16.734 ± 0.643 | 35.971 ± 14.542 |
| nary_matmul_chain_64 | **0.028 ± 0.001** | 0.030 ± 0.000 | 0.049 ± 0.001 | 0.088 ± 0.005 | 0.048 ± 0.004 |
| str_matrix_chain_multiplication_100 | **3.274 ± 0.160** | 4.252 ± 0.043 | 7.401 ± 0.222 | 10.458 ± 0.481 | 10.383 ± 11.085 |
| str_mps_varying_inner_product_200 | **10.955 ± 0.562** | 12.835 ± 0.588 | 16.263 ± 0.346 | 20.153 ± 2.027 | 17.667 ± 6.426 |
| str_nw_mera_closed_120 | 402.568 ± 11.819 | **362.500 ± 14.175** | 671.944 ± 16.365 | 672.048 ± 36.022 | 756.265 ± 61.998 |
| str_nw_mera_open_26 | **360.559 ± 11.821** | 455.114 ± 19.063 | 522.201 ± 21.519 | 724.893 ± 34.943 | 1064.259 ± 39.393 |
| tensornetwork_permutation_focus_step409_316 | **130.378 ± 2.358** | 146.732 ± 2.347 | 303.025 ± 9.149 | 314.617 ± 8.285 | 512.539 ± 40.299 |
| tensornetwork_permutation_light_415 | 147.664 ± 1.697 | **106.293 ± 2.166** | 297.708 ± 6.901 | 328.396 ± 18.910 | 491.266 ± 62.531 |
