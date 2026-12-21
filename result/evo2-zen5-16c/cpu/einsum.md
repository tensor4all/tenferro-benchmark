# CPU Einsum Benchmark Results

- Target profile: `evo2-zen5-16c`
- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`
- Benchmark commit: `095725c5f9f4898ca9eab0a08d28fd04093d2093`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/evo2-zen5-16c/cpu/einsum/20261221_093411/report.md`.


- Suite: `cpu/einsum`
- Target profile: `evo2-zen5-16c`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/evo2-zen5-16c/cpu/einsum/20261221_093411/run.yaml`
- Timestamp: `2026-12-21T00:34:11.174469+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one suite run under `data/results/evo2-zen5-16c/cpu/einsum/20261221_093411`.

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

### Julia / OMEinsum.jl Backend

- Julia: version `1.13.4`, OMEinsum.jl `0.9.4`, BLAS provider `LBTConfig([ILP64] libopenblas64_.so)`, probe threads `1`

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

- `data/results/evo2-zen5-16c/cpu/einsum/20261221_093411/jax_cpu_t1_20261221_093411.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261221_093411/julia_omeinsum_t1_20261221_093411.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261221_093411/pytorch_cpu_t1_20261221_093411.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261221_093411/tenferro_eager_t1_20261221_093411.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261221_093411/tenferro_trace_t1_20261221_093411.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | **1.544 ± 0.005** | 1.546 ± 0.004 | 3.773 ± 0.012 | 3.530 ± 0.021 | 6.141 ± 1.810 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.207 ± 0.001 | **0.205 ± 0.001** | 0.558 ± 0.004 | 0.676 ± 0.004 | 0.420 ± 0.892 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.657 ± 0.002 | 0.660 ± 0.003 | **0.121 ± 0.001** | 0.409 ± 0.108 | 1.558 ± 0.756 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.858 ± 0.003 | 0.656 ± 0.003 | **0.121 ± 0.001** | 0.419 ± 0.097 | 3.359 ± 4.088 |
| bin_elementwise_mul_2048x2048 | 1.313 ± 0.031 | **1.292 ± 0.031** | 7.541 ± 0.038 | 10.049 ± 0.461 | 8.932 ± 2.561 |
| bin_elementwise_mul_512x512 | 0.075 ± 0.000 | **0.073 ± 0.000** | 0.085 ± 0.002 | 0.227 ± 0.118 | 0.103 ± 0.329 |
| bin_matmul_1024 | **23.545 ± 0.012** | 23.583 ± 0.029 | 75.610 ± 0.818 | 52.162 ± 0.034 | 60.793 ± 4.656 |
| bin_matmul_256 | 0.385 ± 0.003 | **0.378 ± 0.004** | 1.208 ± 0.003 | 0.969 ± 0.018 | 0.772 ± 0.018 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.007 ± 0.000 | **0.004 ± 0.000** | 0.020 ± 0.001 | 0.108 ± 0.004 | 0.011 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.020 ± 0.000 | **0.018 ± 0.000** | 0.093 ± 0.001 | 0.152 ± 0.037 | 0.034 ± 0.001 |
| bin_omeinsum_matmul_10x10 | 0.008 ± 0.000 | **0.005 ± 0.000** | 0.019 ± 0.000 | 0.065 ± 0.007 | 0.019 ± 0.001 |
| bin_outer_product_4096 | 32.300 ± 2.173 | 33.057 ± 2.092 | **25.695 ± 1.034** | 26.858 ± 0.085 | 287.510 ± 38.456 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 25.215 ± 0.030 | **25.204 ± 0.013** | 57.928 ± 0.186 | 54.708 ± 0.343 | 51.935 ± 3.632 |
| gm_queen5_5_3.wcsp | 5042.227 ± 15.115 | 4190.233 ± 23.117 | 4578.416 ± 18.619 | **3546.196 ± 36.358** | 6103.515 ± 37.957 |
| lm_batch_likelihood_brackets_4_4d | 16.516 ± 0.060 | 23.050 ± 0.156 | 23.732 ± 0.113 | **12.170 ± 0.181** | 21.756 ± 14.304 |
| lm_batch_likelihood_sentence_3_12d | **32.064 ± 0.069** | 64.978 ± 0.379 | 76.653 ± 0.294 | 64.859 ± 0.179 | 53.064 ± 4.094 |
| lm_batch_likelihood_sentence_4_4d | 18.851 ± 0.069 | 24.726 ± 0.239 | 26.569 ± 0.142 | **13.449 ± 0.023** | 22.672 ± 9.156 |
| nary_matmul_chain_64 | 0.022 ± 0.000 | **0.017 ± 0.000** | 0.052 ± 0.000 | 0.091 ± 0.010 | 0.044 ± 0.010 |
| str_matrix_chain_multiplication_100 | **5.666 ± 0.016** | 5.883 ± 0.034 | 13.310 ± 0.044 | 11.840 ± 0.023 | 12.418 ± 0.461 |
| str_mps_varying_inner_product_200 | **8.499 ± 0.049** | 10.159 ± 0.037 | 19.149 ± 0.063 | 18.789 ± 0.125 | 19.476 ± 3.190 |
| str_nw_mera_closed_120 | **751.500 ± 1.784** | 773.187 ± 1.755 | 1536.871 ± 3.105 | 1698.879 ± 4.700 | 1203.610 ± 2.481 |
| str_nw_mera_open_26 | **576.510 ± 1.871** | 768.826 ± 6.408 | 962.682 ± 7.979 | 1359.804 ± 4.950 | 1195.997 ± 43.138 |
| tensornetwork_permutation_focus_step409_316 | **186.506 ± 0.884** | 300.753 ± 6.329 | 711.729 ± 1.704 | 3301.040 ± 42.521 | 413.219 ± 7.059 |
| tensornetwork_permutation_light_415 | **181.238 ± 0.756** | 207.724 ± 1.444 | 678.910 ± 1.709 | 3237.040 ± 151.886 | 417.105 ± 8.515 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | **1.544 ± 0.005** | 1.546 ± 0.004 | 3.773 ± 0.012 | 3.530 ± 0.021 | 6.141 ± 1.810 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.207 ± 0.001 | **0.205 ± 0.001** | 0.558 ± 0.004 | 0.676 ± 0.004 | 0.420 ± 0.892 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.657 ± 0.002 | 0.660 ± 0.003 | **0.121 ± 0.001** | 0.409 ± 0.108 | 1.558 ± 0.756 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.858 ± 0.003 | 0.656 ± 0.003 | **0.121 ± 0.001** | 0.419 ± 0.097 | 3.359 ± 4.088 |
| bin_elementwise_mul_2048x2048 | 1.313 ± 0.031 | **1.292 ± 0.031** | 7.541 ± 0.038 | 10.049 ± 0.461 | 8.932 ± 2.561 |
| bin_elementwise_mul_512x512 | 0.075 ± 0.000 | **0.073 ± 0.000** | 0.085 ± 0.002 | 0.227 ± 0.118 | 0.103 ± 0.329 |
| bin_matmul_1024 | **23.545 ± 0.012** | 23.583 ± 0.029 | 75.610 ± 0.818 | 52.162 ± 0.034 | 60.793 ± 4.656 |
| bin_matmul_256 | 0.385 ± 0.003 | **0.378 ± 0.004** | 1.208 ± 0.003 | 0.969 ± 0.018 | 0.772 ± 0.018 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.007 ± 0.000 | **0.004 ± 0.000** | 0.020 ± 0.001 | 0.108 ± 0.004 | 0.011 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.020 ± 0.000 | **0.018 ± 0.000** | 0.093 ± 0.001 | 0.152 ± 0.037 | 0.034 ± 0.001 |
| bin_omeinsum_matmul_10x10 | 0.008 ± 0.000 | **0.005 ± 0.000** | 0.019 ± 0.000 | 0.065 ± 0.007 | 0.019 ± 0.001 |
| bin_outer_product_4096 | 32.300 ± 2.173 | 33.057 ± 2.092 | **25.695 ± 1.034** | 26.858 ± 0.085 | 287.510 ± 38.456 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 25.215 ± 0.030 | **25.204 ± 0.013** | 57.928 ± 0.186 | 54.708 ± 0.343 | 51.935 ± 3.632 |
| gm_queen5_5_3.wcsp | **1433.398 ± 9.987** | 1532.150 ± 6.784 | 1933.421 ± 3.556 | 1492.891 ± 12.550 | 2345.857 ± 7.276 |
| lm_batch_likelihood_brackets_4_4d | 17.970 ± 0.078 | 21.886 ± 0.244 | 25.853 ± 0.072 | **13.099 ± 0.163** | 22.100 ± 10.705 |
| lm_batch_likelihood_sentence_3_12d | **38.015 ± 0.208** | 67.815 ± 0.514 | 56.559 ± 0.066 | 84.773 ± 0.142 | 61.295 ± 50.850 |
| lm_batch_likelihood_sentence_4_4d | 16.956 ± 0.135 | 24.112 ± 0.207 | 27.962 ± 0.061 | **12.712 ± 0.048** | 21.353 ± 10.567 |
| nary_matmul_chain_64 | 0.022 ± 0.000 | **0.017 ± 0.000** | 0.052 ± 0.000 | 0.091 ± 0.010 | 0.044 ± 0.010 |
| str_matrix_chain_multiplication_100 | **6.101 ± 0.082** | 6.201 ± 0.062 | 13.235 ± 0.032 | 11.655 ± 0.034 | 12.404 ± 0.702 |
| str_mps_varying_inner_product_200 | **11.779 ± 0.026** | 11.829 ± 0.092 | 17.586 ± 0.044 | 17.423 ± 0.127 | 17.689 ± 9.862 |
| str_nw_mera_closed_120 | 709.219 ± 1.951 | **670.777 ± 1.486** | 1296.982 ± 1.886 | 1481.572 ± 2.982 | 1057.419 ± 39.856 |
| str_nw_mera_open_26 | **586.294 ± 1.966** | 755.243 ± 3.168 | 984.339 ± 1.887 | 1410.463 ± 4.543 | 1135.935 ± 45.760 |
| tensornetwork_permutation_focus_step409_316 | **186.506 ± 0.884** | 300.753 ± 6.329 | 711.729 ± 1.704 | 3301.040 ± 42.521 | 413.219 ± 7.059 |
| tensornetwork_permutation_light_415 | **181.238 ± 0.756** | 207.724 ± 1.444 | 678.910 ± 1.709 | 3237.040 ± 151.886 | 417.105 ± 8.515 |

## Threads: 4

Source report: `data/results/evo2-zen5-16c/cpu/einsum/20261221_101900/report.md`.


- Suite: `cpu/einsum`
- Target profile: `evo2-zen5-16c`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/evo2-zen5-16c/cpu/einsum/20261221_101900/run.yaml`
- Timestamp: `2026-12-21T01:19:00.336788+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one suite run under `data/results/evo2-zen5-16c/cpu/einsum/20261221_101900`.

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

### Julia / OMEinsum.jl Backend

- Julia: version `1.13.4`, OMEinsum.jl `0.9.4`, BLAS provider `LBTConfig([ILP64] libopenblas64_.so)`, probe threads `4`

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

- `data/results/evo2-zen5-16c/cpu/einsum/20261221_101900/jax_cpu_t4_20261221_101900.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261221_101900/julia_omeinsum_t4_20261221_101900.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261221_101900/pytorch_cpu_t4_20261221_101900.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261221_101900/tenferro_eager_t4_20261221_101900.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261221_101900/tenferro_trace_t4_20261221_101900.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 0.458 ± 0.005 | **0.450 ± 0.004** | 0.990 ± 0.019 | 1.520 ± 0.114 | 4.424 ± 1.129 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.082 ± 0.001 | **0.077 ± 0.001** | 0.157 ± 0.002 | 0.687 ± 0.004 | 0.428 ± 0.519 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.169 ± 0.001 | 0.167 ± 0.001 | **0.047 ± 0.001** | 0.217 ± 0.054 | 1.612 ± 0.434 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.136 ± 0.001 | 0.163 ± 0.001 | **0.045 ± 0.002** | 0.328 ± 0.161 | 3.887 ± 2.650 |
| bin_elementwise_mul_2048x2048 | 0.370 ± 0.014 | **0.368 ± 0.009** | 2.757 ± 0.497 | 3.763 ± 0.444 | 8.826 ± 2.345 |
| bin_elementwise_mul_512x512 | 0.032 ± 0.001 | **0.027 ± 0.001** | 0.038 ± 0.004 | 0.176 ± 0.060 | 0.089 ± 0.336 |
| bin_matmul_1024 | 6.124 ± 0.013 | **6.106 ± 0.018** | 39.377 ± 0.985 | 13.615 ± 0.561 | 37.804 ± 2.900 |
| bin_matmul_256 | 0.108 ± 0.001 | **0.102 ± 0.000** | 0.606 ± 0.002 | 0.349 ± 0.104 | 0.454 ± 0.029 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.007 ± 0.000 | **0.004 ± 0.000** | 0.020 ± 0.000 | 0.109 ± 0.005 | 0.011 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.019 ± 0.001 | **0.018 ± 0.001** | 0.095 ± 0.002 | 0.163 ± 0.069 | 0.036 ± 0.020 |
| bin_omeinsum_matmul_10x10 | 0.012 ± 0.000 | **0.008 ± 0.000** | 0.019 ± 0.000 | 0.067 ± 0.008 | 0.018 ± 0.001 |
| bin_outer_product_4096 | 8.704 ± 0.545 | 9.347 ± 0.214 | **8.269 ± 0.127** | 8.841 ± 0.428 | 220.466 ± 26.941 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 6.882 ± 0.010 | **6.654 ± 0.012** | 20.102 ± 0.151 | 15.078 ± 0.127 | 28.220 ± 5.564 |
| gm_queen5_5_3.wcsp | 1805.657 ± 13.582 | 1947.714 ± 7.691 | 1830.503 ± 32.474 | **1463.838 ± 24.482** | 5549.881 ± 33.313 |
| lm_batch_likelihood_brackets_4_4d | **6.494 ± 0.025** | 8.746 ± 0.167 | 6.816 ± 0.059 | 12.103 ± 0.229 | 20.860 ± 8.627 |
| lm_batch_likelihood_sentence_3_12d | **9.721 ± 0.028** | 22.384 ± 0.123 | 30.859 ± 0.294 | 26.082 ± 2.476 | 32.937 ± 6.080 |
| lm_batch_likelihood_sentence_4_4d | **7.205 ± 0.045** | 9.176 ± 0.163 | 7.407 ± 0.031 | 12.038 ± 0.413 | 20.663 ± 8.156 |
| nary_matmul_chain_64 | 0.018 ± 0.001 | **0.016 ± 0.000** | 0.040 ± 0.001 | 0.089 ± 0.005 | 0.067 ± 0.012 |
| str_matrix_chain_multiplication_100 | **1.996 ± 0.038** | 2.338 ± 0.012 | 4.961 ± 0.019 | 4.976 ± 0.102 | 8.230 ± 1.367 |
| str_mps_varying_inner_product_200 | **6.041 ± 0.049** | 7.143 ± 0.038 | 12.357 ± 0.108 | 15.137 ± 0.092 | 19.490 ± 6.070 |
| str_nw_mera_closed_120 | **256.016 ± 1.568** | 263.320 ± 0.509 | 518.019 ± 1.799 | 454.781 ± 6.047 | 565.677 ± 3.656 |
| str_nw_mera_open_26 | **235.664 ± 5.621** | 276.363 ± 0.993 | 315.290 ± 1.622 | 356.790 ± 13.539 | 704.084 ± 22.006 |
| tensornetwork_permutation_focus_step409_316 | **91.560 ± 1.973** | 110.404 ± 4.456 | 224.705 ± 0.421 | 298.653 ± 41.701 | 299.624 ± 12.818 |
| tensornetwork_permutation_light_415 | 92.178 ± 0.803 | **74.125 ± 0.465** | 217.085 ± 0.706 | 315.615 ± 48.965 | 306.888 ± 31.000 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 0.458 ± 0.005 | **0.450 ± 0.004** | 0.990 ± 0.019 | 1.520 ± 0.114 | 4.424 ± 1.129 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.082 ± 0.001 | **0.077 ± 0.001** | 0.157 ± 0.002 | 0.687 ± 0.004 | 0.428 ± 0.519 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.169 ± 0.001 | 0.167 ± 0.001 | **0.047 ± 0.001** | 0.217 ± 0.054 | 1.612 ± 0.434 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.136 ± 0.001 | 0.163 ± 0.001 | **0.045 ± 0.002** | 0.328 ± 0.161 | 3.887 ± 2.650 |
| bin_elementwise_mul_2048x2048 | 0.370 ± 0.014 | **0.368 ± 0.009** | 2.757 ± 0.497 | 3.763 ± 0.444 | 8.826 ± 2.345 |
| bin_elementwise_mul_512x512 | 0.032 ± 0.001 | **0.027 ± 0.001** | 0.038 ± 0.004 | 0.176 ± 0.060 | 0.089 ± 0.336 |
| bin_matmul_1024 | 6.124 ± 0.013 | **6.106 ± 0.018** | 39.377 ± 0.985 | 13.615 ± 0.561 | 37.804 ± 2.900 |
| bin_matmul_256 | 0.108 ± 0.001 | **0.102 ± 0.000** | 0.606 ± 0.002 | 0.349 ± 0.104 | 0.454 ± 0.029 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.007 ± 0.000 | **0.004 ± 0.000** | 0.020 ± 0.000 | 0.109 ± 0.005 | 0.011 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.019 ± 0.001 | **0.018 ± 0.001** | 0.095 ± 0.002 | 0.163 ± 0.069 | 0.036 ± 0.020 |
| bin_omeinsum_matmul_10x10 | 0.012 ± 0.000 | **0.008 ± 0.000** | 0.019 ± 0.000 | 0.067 ± 0.008 | 0.018 ± 0.001 |
| bin_outer_product_4096 | 8.704 ± 0.545 | 9.347 ± 0.214 | **8.269 ± 0.127** | 8.841 ± 0.428 | 220.466 ± 26.941 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 6.882 ± 0.010 | **6.654 ± 0.012** | 20.102 ± 0.151 | 15.078 ± 0.127 | 28.220 ± 5.564 |
| gm_queen5_5_3.wcsp | **467.242 ± 2.440** | 503.881 ± 2.650 | 779.350 ± 2.909 | 621.986 ± 11.359 | 2039.104 ± 40.089 |
| lm_batch_likelihood_brackets_4_4d | **6.704 ± 0.030** | 8.388 ± 0.097 | 7.340 ± 0.038 | 11.865 ± 0.390 | 19.688 ± 22.170 |
| lm_batch_likelihood_sentence_3_12d | **11.444 ± 0.086** | 23.741 ± 0.350 | 16.801 ± 0.194 | 28.568 ± 2.082 | 54.173 ± 26.358 |
| lm_batch_likelihood_sentence_4_4d | **6.349 ± 0.036** | 8.892 ± 0.063 | 7.988 ± 0.038 | 11.799 ± 0.712 | 18.009 ± 18.710 |
| nary_matmul_chain_64 | 0.018 ± 0.001 | **0.016 ± 0.000** | 0.040 ± 0.001 | 0.089 ± 0.005 | 0.067 ± 0.012 |
| str_matrix_chain_multiplication_100 | **2.232 ± 0.121** | 2.493 ± 0.096 | 4.923 ± 0.014 | 4.964 ± 0.100 | 7.940 ± 0.617 |
| str_mps_varying_inner_product_200 | **7.417 ± 0.080** | 8.232 ± 0.093 | 12.160 ± 0.031 | 14.045 ± 0.240 | 17.770 ± 1.797 |
| str_nw_mera_closed_120 | 256.457 ± 0.942 | **224.550 ± 4.186** | 410.133 ± 0.937 | 365.033 ± 1.837 | 466.634 ± 11.182 |
| str_nw_mera_open_26 | **234.159 ± 0.993** | 282.693 ± 1.899 | 319.557 ± 1.337 | 365.775 ± 2.683 | 663.894 ± 18.519 |
| tensornetwork_permutation_focus_step409_316 | **91.560 ± 1.973** | 110.404 ± 4.456 | 224.705 ± 0.421 | 298.653 ± 41.701 | 299.624 ± 12.818 |
| tensornetwork_permutation_light_415 | 92.178 ± 0.803 | **74.125 ± 0.465** | 217.085 ± 0.706 | 315.615 ± 48.965 | 306.888 ± 31.000 |

## Threads: 8

Source report: `data/results/evo2-zen5-16c/cpu/einsum/20261221_105046/report.md`.


- Suite: `cpu/einsum`
- Target profile: `evo2-zen5-16c`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/evo2-zen5-16c/cpu/einsum/20261221_105046/run.yaml`
- Timestamp: `2026-12-21T01:50:46.289497+00:00`

Latest run: `./scripts/run_all.sh 8`.

This file is generated from one suite run under `data/results/evo2-zen5-16c/cpu/einsum/20261221_105046`.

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

### Julia / OMEinsum.jl Backend

- Julia: version `1.13.4`, OMEinsum.jl `0.9.4`, BLAS provider `LBTConfig([ILP64] libopenblas64_.so)`, probe threads `8`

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

- `data/results/evo2-zen5-16c/cpu/einsum/20261221_105046/jax_cpu_t8_20261221_105046.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261221_105046/julia_omeinsum_t8_20261221_105046.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261221_105046/pytorch_cpu_t8_20261221_105046.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261221_105046/tenferro_eager_t8_20261221_105046.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261221_105046/tenferro_trace_t8_20261221_105046.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=8, OMP_NUM_THREADS=8, RAYON_NUM_THREADS=8.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 0.272 ± 0.004 | **0.268 ± 0.003** | 0.511 ± 0.009 | 1.551 ± 0.086 | 4.884 ± 5.554 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.067 ± 0.001 | **0.063 ± 0.000** | 0.089 ± 0.001 | 0.684 ± 0.010 | 0.502 ± 0.624 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.092 ± 0.002 | 0.090 ± 0.001 | **0.032 ± 0.002** | 0.230 ± 0.054 | 1.669 ± 1.391 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.074 ± 0.001 | 0.106 ± 0.020 | **0.032 ± 0.001** | 0.284 ± 0.116 | 3.200 ± 1.782 |
| bin_elementwise_mul_2048x2048 | 0.187 ± 0.005 | **0.182 ± 0.005** | 1.689 ± 0.205 | 4.057 ± 0.668 | 8.827 ± 0.324 |
| bin_elementwise_mul_512x512 | 0.019 ± 0.000 | **0.016 ± 0.000** | 0.024 ± 0.001 | 0.250 ± 0.117 | 0.085 ± 0.342 |
| bin_matmul_1024 | 3.128 ± 0.009 | **3.122 ± 0.017** | 21.197 ± 0.374 | 7.323 ± 0.894 | 35.841 ± 7.248 |
| bin_matmul_256 | 0.062 ± 0.000 | **0.057 ± 0.000** | 0.325 ± 0.003 | 0.249 ± 0.070 | 0.383 ± 0.006 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.007 ± 0.000 | **0.004 ± 0.000** | 0.019 ± 0.001 | 0.109 ± 0.003 | 0.011 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.019 ± 0.001 | **0.018 ± 0.000** | 0.093 ± 0.001 | 0.155 ± 0.036 | 0.033 ± 0.002 |
| bin_omeinsum_matmul_10x10 | 0.012 ± 0.000 | **0.007 ± 0.000** | 0.019 ± 0.000 | 0.067 ± 0.009 | 0.019 ± 0.001 |
| bin_outer_product_4096 | **5.205 ± 1.217** | 5.585 ± 0.376 | 5.266 ± 0.263 | 8.639 ± 0.348 | 223.661 ± 33.373 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 3.763 ± 0.027 | **3.680 ± 0.019** | 12.497 ± 0.164 | 9.079 ± 0.712 | 26.983 ± 9.507 |
| gm_queen5_5_3.wcsp | 1237.264 ± 2.485 | 1231.537 ± 6.566 | **1209.237 ± 10.403** | 1416.240 ± 18.210 | 5518.928 ± 39.965 |
| lm_batch_likelihood_brackets_4_4d | **4.546 ± 0.041** | 6.562 ± 0.078 | 4.780 ± 0.015 | 11.738 ± 0.320 | 19.293 ± 5.773 |
| lm_batch_likelihood_sentence_3_12d | **5.673 ± 0.044** | 14.046 ± 0.197 | 22.923 ± 0.376 | 19.447 ± 3.942 | 30.578 ± 3.012 |
| lm_batch_likelihood_sentence_4_4d | 5.279 ± 0.084 | 6.843 ± 0.113 | **5.223 ± 0.037** | 11.972 ± 0.416 | 16.206 ± 5.829 |
| nary_matmul_chain_64 | 0.017 ± 0.000 | **0.015 ± 0.000** | 0.034 ± 0.000 | 0.092 ± 0.010 | 0.061 ± 0.023 |
| str_matrix_chain_multiplication_100 | **1.390 ± 0.028** | 1.977 ± 0.134 | 3.604 ± 0.128 | 5.420 ± 0.195 | 7.001 ± 0.481 |
| str_mps_varying_inner_product_200 | **5.222 ± 0.052** | 6.907 ± 0.025 | 10.239 ± 0.048 | 19.941 ± 0.619 | 19.556 ± 2.496 |
| str_nw_mera_closed_120 | **161.071 ± 0.439** | 194.345 ± 0.767 | 341.977 ± 2.624 | 299.958 ± 12.459 | 467.260 ± 16.988 |
| str_nw_mera_open_26 | **184.315 ± 5.318** | 211.796 ± 1.895 | 195.494 ± 1.625 | 240.167 ± 6.748 | 646.913 ± 20.439 |
| tensornetwork_permutation_focus_step409_316 | **60.269 ± 0.439** | 134.477 ± 3.569 | 123.538 ± 0.677 | 600.716 ± 80.074 | 289.623 ± 18.222 |
| tensornetwork_permutation_light_415 | **61.520 ± 0.287** | 95.346 ± 3.388 | 121.461 ± 0.586 | 549.711 ± 87.717 | 288.555 ± 8.382 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=8, OMP_NUM_THREADS=8, RAYON_NUM_THREADS=8.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 0.272 ± 0.004 | **0.268 ± 0.003** | 0.511 ± 0.009 | 1.551 ± 0.086 | 4.884 ± 5.554 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.067 ± 0.001 | **0.063 ± 0.000** | 0.089 ± 0.001 | 0.684 ± 0.010 | 0.502 ± 0.624 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.092 ± 0.002 | 0.090 ± 0.001 | **0.032 ± 0.002** | 0.230 ± 0.054 | 1.669 ± 1.391 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.074 ± 0.001 | 0.106 ± 0.020 | **0.032 ± 0.001** | 0.284 ± 0.116 | 3.200 ± 1.782 |
| bin_elementwise_mul_2048x2048 | 0.187 ± 0.005 | **0.182 ± 0.005** | 1.689 ± 0.205 | 4.057 ± 0.668 | 8.827 ± 0.324 |
| bin_elementwise_mul_512x512 | 0.019 ± 0.000 | **0.016 ± 0.000** | 0.024 ± 0.001 | 0.250 ± 0.117 | 0.085 ± 0.342 |
| bin_matmul_1024 | 3.128 ± 0.009 | **3.122 ± 0.017** | 21.197 ± 0.374 | 7.323 ± 0.894 | 35.841 ± 7.248 |
| bin_matmul_256 | 0.062 ± 0.000 | **0.057 ± 0.000** | 0.325 ± 0.003 | 0.249 ± 0.070 | 0.383 ± 0.006 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.007 ± 0.000 | **0.004 ± 0.000** | 0.019 ± 0.001 | 0.109 ± 0.003 | 0.011 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.019 ± 0.001 | **0.018 ± 0.000** | 0.093 ± 0.001 | 0.155 ± 0.036 | 0.033 ± 0.002 |
| bin_omeinsum_matmul_10x10 | 0.012 ± 0.000 | **0.007 ± 0.000** | 0.019 ± 0.000 | 0.067 ± 0.009 | 0.019 ± 0.001 |
| bin_outer_product_4096 | **5.205 ± 1.217** | 5.585 ± 0.376 | 5.266 ± 0.263 | 8.639 ± 0.348 | 223.661 ± 33.373 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 3.763 ± 0.027 | **3.680 ± 0.019** | 12.497 ± 0.164 | 9.079 ± 0.712 | 26.983 ± 9.507 |
| gm_queen5_5_3.wcsp | 318.990 ± 1.481 | **316.737 ± 4.815** | 517.849 ± 3.146 | 528.178 ± 19.512 | 1996.249 ± 32.378 |
| lm_batch_likelihood_brackets_4_4d | **4.714 ± 0.078** | 6.391 ± 0.052 | 4.978 ± 0.038 | 11.827 ± 0.162 | 19.381 ± 22.520 |
| lm_batch_likelihood_sentence_3_12d | **6.498 ± 0.047** | 15.651 ± 0.155 | 10.356 ± 0.034 | 20.300 ± 0.524 | 36.202 ± 16.675 |
| lm_batch_likelihood_sentence_4_4d | **4.479 ± 0.067** | 6.708 ± 0.063 | 5.216 ± 0.026 | 11.979 ± 3.394 | 19.510 ± 19.395 |
| nary_matmul_chain_64 | 0.017 ± 0.000 | **0.015 ± 0.000** | 0.034 ± 0.000 | 0.092 ± 0.010 | 0.061 ± 0.023 |
| str_matrix_chain_multiplication_100 | **1.327 ± 0.011** | 1.968 ± 0.153 | 3.591 ± 0.143 | 5.516 ± 0.133 | 7.346 ± 0.792 |
| str_mps_varying_inner_product_200 | **6.601 ± 0.071** | 7.706 ± 0.108 | 10.127 ± 0.047 | 18.474 ± 0.365 | 18.299 ± 2.138 |
| str_nw_mera_closed_120 | 216.975 ± 0.900 | **183.351 ± 0.940** | 249.237 ± 0.676 | 218.135 ± 7.170 | 367.663 ± 10.262 |
| str_nw_mera_open_26 | **189.181 ± 5.339** | 211.688 ± 2.743 | 200.852 ± 1.984 | 253.833 ± 4.063 | 606.687 ± 15.940 |
| tensornetwork_permutation_focus_step409_316 | **60.269 ± 0.439** | 134.477 ± 3.569 | 123.538 ± 0.677 | 600.716 ± 80.074 | 289.623 ± 18.222 |
| tensornetwork_permutation_light_415 | **61.520 ± 0.287** | 95.346 ± 3.388 | 121.461 ± 0.586 | 549.711 ± 87.717 | 288.555 ± 8.382 |
