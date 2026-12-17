# CPU Einsum Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `6ce8cc43bf5d78624d900c767fea7bc15be56bca`
- Benchmark commit: `eccd6659e476f186ac9c6166915b1efcbb1900d5`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261217_175245/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261217_175245/run.yaml`
- Timestamp: `2026-12-17T17:52:45.124312+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261217_175245`.

- tenferro-rs commit: `6ce8cc43bf5d78624d900c767fea7bc15be56bca`

### CPU Information

- Model: `Intel(R) Xeon(R) 6973P-C`
- Vendor: `GenuineIntel`
- Logical CPUs: `4`
- Sockets: `1`
- Cores per socket: `2`
- Threads per core: `2`
- NUMA nodes: `1`
- Transparent huge pages: `madvise (always [madvise] never)`
- Transparent huge page defrag: `madvise (always defer defer+madvise [madvise] never)`
- Python platform: `Linux-7.0.0-1020-azure-x86_64-with-glibc2.39`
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

- `data/results/amd-cpu/cpu/einsum/20261217_175245/jax_cpu_t1_20261217_175245.log`
- `data/results/amd-cpu/cpu/einsum/20261217_175245/julia_omeinsum_t1_20261217_175245.log`
- `data/results/amd-cpu/cpu/einsum/20261217_175245/pytorch_cpu_t1_20261217_175245.log`
- `data/results/amd-cpu/cpu/einsum/20261217_175245/tenferro_eager_t1_20261217_175245.log`
- `data/results/amd-cpu/cpu/einsum/20261217_175245/tenferro_trace_t1_20261217_175245.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.848 ± 0.019 | 1.838 ± 0.056 | **1.688 ± 0.017** | 4.227 ± 0.063 | 8.603 ± 3.640 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.345 ± 0.027 | **0.222 ± 0.006** | 0.267 ± 0.032 | 0.834 ± 0.020 | 0.753 ± 1.432 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.492 ± 0.020 | 0.485 ± 0.017 | **0.340 ± 0.022** | 0.493 ± 0.034 | 3.005 ± 2.114 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.820 ± 0.020 | 0.490 ± 0.017 | **0.327 ± 0.033** | 0.487 ± 0.030 | 4.884 ± 5.144 |
| bin_elementwise_mul_2048x2048 | 1.560 ± 0.023 | **1.464 ± 0.107** | 11.849 ± 0.801 | 18.241 ± 0.225 | 14.552 ± 2.134 |
| bin_elementwise_mul_512x512 | **0.218 ± 0.009** | 0.229 ± 0.035 | 0.250 ± 0.027 | 0.499 ± 0.027 | 0.326 ± 0.486 |
| bin_matmul_1024 | 28.658 ± 0.708 | 30.150 ± 1.202 | **25.534 ± 0.996** | 60.777 ± 2.035 | 59.622 ± 10.929 |
| bin_matmul_256 | 0.469 ± 0.045 | **0.434 ± 0.014** | 0.478 ± 0.051 | 1.073 ± 0.013 | 0.883 ± 0.044 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.008 ± 0.000 | **0.004 ± 0.000** | 0.024 ± 0.010 | 0.113 ± 0.015 | 0.011 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.023 ± 0.002** | **0.023 ± 0.004** | 0.102 ± 0.004 | 0.189 ± 0.016 | 0.048 ± 0.019 |
| bin_omeinsum_matmul_10x10 | 0.009 ± 0.001 | **0.005 ± 0.000** | 0.019 ± 0.008 | 0.091 ± 0.008 | 0.020 ± 0.002 |
| bin_outer_product_4096 | 51.335 ± 0.692 | 51.272 ± 0.801 | **44.002 ± 0.592** | 46.664 ± 0.920 | 303.046 ± 41.924 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 28.845 ± 0.180 | **28.773 ± 0.222** | 36.435 ± 1.158 | 67.946 ± 1.968 | 50.212 ± 6.204 |
| gm_queen5_5_3.wcsp | 6356.981 ± 140.593 | **4595.291 ± 111.510** | 4812.982 ± 58.904 | 5388.817 ± 56.011 | 7529.061 ± 88.735 |
| lm_batch_likelihood_brackets_4_4d | 19.669 ± 0.384 | 34.997 ± 2.441 | 22.596 ± 0.588 | **16.883 ± 0.696** | 35.890 ± 13.357 |
| lm_batch_likelihood_sentence_3_12d | 37.836 ± 2.885 | 99.440 ± 4.510 | **29.551 ± 0.654** | 85.646 ± 6.100 | 71.558 ± 2.406 |
| lm_batch_likelihood_sentence_4_4d | 21.802 ± 0.460 | 38.002 ± 2.127 | 26.487 ± 0.521 | **19.611 ± 0.612** | 39.354 ± 14.475 |
| nary_matmul_chain_64 | 0.028 ± 0.001 | **0.023 ± 0.009** | 0.043 ± 0.003 | 0.153 ± 0.005 | 0.054 ± 0.016 |
| str_matrix_chain_multiplication_100 | **7.618 ± 0.224** | 9.323 ± 0.891 | 7.985 ± 0.588 | 16.792 ± 0.664 | 15.255 ± 0.406 |
| str_mps_varying_inner_product_200 | 10.764 ± 0.663 | 11.081 ± 1.148 | **9.267 ± 0.190** | 24.643 ± 2.949 | 22.296 ± 3.556 |
| str_nw_mera_closed_120 | **915.443 ± 8.278** | 975.987 ± 7.962 | 1192.565 ± 31.780 | 2351.853 ± 22.269 | 1538.181 ± 44.023 |
| str_nw_mera_open_26 | **752.267 ± 4.692** | 1097.173 ± 39.945 | 785.682 ± 13.111 | 1910.033 ± 23.822 | 1358.852 ± 62.618 |
| tensornetwork_permutation_focus_step409_316 | **236.703 ± 7.109** | 393.939 ± 10.583 | 502.172 ± 6.530 | 727.370 ± 22.345 | 478.212 ± 119.619 |
| tensornetwork_permutation_light_415 | **245.040 ± 9.606** | 287.584 ± 4.540 | 462.858 ± 7.352 | 753.220 ± 23.907 | 479.764 ± 9.156 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.848 ± 0.019 | 1.838 ± 0.056 | **1.688 ± 0.017** | 4.227 ± 0.063 | 8.603 ± 3.640 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.345 ± 0.027 | **0.222 ± 0.006** | 0.267 ± 0.032 | 0.834 ± 0.020 | 0.753 ± 1.432 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.492 ± 0.020 | 0.485 ± 0.017 | **0.340 ± 0.022** | 0.493 ± 0.034 | 3.005 ± 2.114 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.820 ± 0.020 | 0.490 ± 0.017 | **0.327 ± 0.033** | 0.487 ± 0.030 | 4.884 ± 5.144 |
| bin_elementwise_mul_2048x2048 | 1.560 ± 0.023 | **1.464 ± 0.107** | 11.849 ± 0.801 | 18.241 ± 0.225 | 14.552 ± 2.134 |
| bin_elementwise_mul_512x512 | **0.218 ± 0.009** | 0.229 ± 0.035 | 0.250 ± 0.027 | 0.499 ± 0.027 | 0.326 ± 0.486 |
| bin_matmul_1024 | 28.658 ± 0.708 | 30.150 ± 1.202 | **25.534 ± 0.996** | 60.777 ± 2.035 | 59.622 ± 10.929 |
| bin_matmul_256 | 0.469 ± 0.045 | **0.434 ± 0.014** | 0.478 ± 0.051 | 1.073 ± 0.013 | 0.883 ± 0.044 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.008 ± 0.000 | **0.004 ± 0.000** | 0.024 ± 0.010 | 0.113 ± 0.015 | 0.011 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.023 ± 0.002** | **0.023 ± 0.004** | 0.102 ± 0.004 | 0.189 ± 0.016 | 0.048 ± 0.019 |
| bin_omeinsum_matmul_10x10 | 0.009 ± 0.001 | **0.005 ± 0.000** | 0.019 ± 0.008 | 0.091 ± 0.008 | 0.020 ± 0.002 |
| bin_outer_product_4096 | 51.335 ± 0.692 | 51.272 ± 0.801 | **44.002 ± 0.592** | 46.664 ± 0.920 | 303.046 ± 41.924 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 28.845 ± 0.180 | **28.773 ± 0.222** | 36.435 ± 1.158 | 67.946 ± 1.968 | 50.212 ± 6.204 |
| gm_queen5_5_3.wcsp | 1892.287 ± 19.930 | **1780.720 ± 14.005** | 1996.724 ± 22.251 | 2209.515 ± 24.480 | 2725.640 ± 38.800 |
| lm_batch_likelihood_brackets_4_4d | 24.524 ± 3.947 | 33.570 ± 1.928 | 21.558 ± 0.640 | **17.012 ± 1.228** | 36.908 ± 17.058 |
| lm_batch_likelihood_sentence_3_12d | 45.706 ± 6.352 | 118.949 ± 2.488 | **31.951 ± 4.140** | 74.436 ± 2.999 | 106.577 ± 43.923 |
| lm_batch_likelihood_sentence_4_4d | 22.587 ± 2.675 | 36.757 ± 1.791 | 22.281 ± 0.713 | **18.083 ± 0.392** | 37.282 ± 17.854 |
| nary_matmul_chain_64 | 0.028 ± 0.001 | **0.023 ± 0.009** | 0.043 ± 0.003 | 0.153 ± 0.005 | 0.054 ± 0.016 |
| str_matrix_chain_multiplication_100 | 8.197 ± 0.383 | 8.245 ± 0.237 | **7.197 ± 0.356** | 16.478 ± 0.233 | 16.482 ± 2.049 |
| str_mps_varying_inner_product_200 | 12.052 ± 1.409 | 13.748 ± 0.658 | **8.971 ± 0.266** | 27.257 ± 0.963 | 21.997 ± 1.508 |
| str_nw_mera_closed_120 | 869.408 ± 3.207 | **839.287 ± 19.871** | 932.342 ± 11.679 | 2031.172 ± 11.291 | 1214.120 ± 33.800 |
| str_nw_mera_open_26 | **767.885 ± 8.470** | 1100.573 ± 16.996 | 808.519 ± 12.388 | 1924.154 ± 33.937 | 1316.262 ± 53.726 |
| tensornetwork_permutation_focus_step409_316 | **236.703 ± 7.109** | 393.939 ± 10.583 | 502.172 ± 6.530 | 727.370 ± 22.345 | 478.212 ± 119.619 |
| tensornetwork_permutation_light_415 | **245.040 ± 9.606** | 287.584 ± 4.540 | 462.858 ± 7.352 | 753.220 ± 23.907 | 479.764 ± 9.156 |

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261217_182628/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261217_182628/run.yaml`
- Timestamp: `2026-12-17T18:26:28.739531+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261217_182628`.

- tenferro-rs commit: `6ce8cc43bf5d78624d900c767fea7bc15be56bca`

### CPU Information

- Model: `Intel(R) Xeon(R) 6973P-C`
- Vendor: `GenuineIntel`
- Logical CPUs: `4`
- Sockets: `1`
- Cores per socket: `2`
- Threads per core: `2`
- NUMA nodes: `1`
- Transparent huge pages: `madvise (always [madvise] never)`
- Transparent huge page defrag: `madvise (always defer defer+madvise [madvise] never)`
- Python platform: `Linux-7.0.0-1020-azure-x86_64-with-glibc2.39`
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

- `data/results/amd-cpu/cpu/einsum/20261217_182628/jax_cpu_t4_20261217_182628.log`
- `data/results/amd-cpu/cpu/einsum/20261217_182628/julia_omeinsum_t4_20261217_182628.log`
- `data/results/amd-cpu/cpu/einsum/20261217_182628/pytorch_cpu_t4_20261217_182628.log`
- `data/results/amd-cpu/cpu/einsum/20261217_182628/tenferro_eager_t4_20261217_182628.log`
- `data/results/amd-cpu/cpu/einsum/20261217_182628/tenferro_trace_t4_20261217_182628.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.030 ± 0.014 | 1.025 ± 0.018 | **0.954 ± 0.684** | 2.768 ± 0.460 | 10.889 ± 5.165 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.186 ± 0.009 | 0.173 ± 0.007 | **0.147 ± 0.045** | 0.754 ± 0.022 | 0.687 ± 0.432 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.244 ± 0.012 | 0.238 ± 0.010 | **0.184 ± 0.019** | 0.527 ± 0.055 | 1.976 ± 2.205 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.275 ± 0.023 | 0.237 ± 0.023 | **0.187 ± 0.019** | 0.496 ± 0.033 | 3.802 ± 4.730 |
| bin_elementwise_mul_2048x2048 | 0.618 ± 0.058 | **0.605 ± 0.021** | 5.293 ± 0.213 | 9.819 ± 0.281 | 14.817 ± 1.183 |
| bin_elementwise_mul_512x512 | 0.121 ± 0.002 | **0.118 ± 0.003** | 0.134 ± 0.014 | 0.468 ± 0.045 | 0.312 ± 0.516 |
| bin_matmul_1024 | 16.407 ± 0.106 | 15.990 ± 0.177 | **13.194 ± 0.122** | 31.176 ± 1.034 | 48.582 ± 6.792 |
| bin_matmul_256 | 0.237 ± 0.019 | **0.225 ± 0.017** | 0.257 ± 0.025 | 0.818 ± 0.051 | 0.703 ± 0.256 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.011 ± 0.000 | **0.007 ± 0.000** | 0.025 ± 0.002 | 0.122 ± 0.019 | 0.012 ± 0.003 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.028 ± 0.001 | **0.026 ± 0.002** | 0.111 ± 0.015 | 0.198 ± 0.017 | 0.043 ± 0.003 |
| bin_omeinsum_matmul_10x10 | 0.016 ± 0.000 | **0.011 ± 0.001** | 0.020 ± 0.001 | 0.091 ± 0.008 | 0.022 ± 0.001 |
| bin_outer_product_4096 | 19.865 ± 1.980 | 19.089 ± 0.455 | **16.421 ± 0.373** | 25.685 ± 0.273 | 300.178 ± 33.575 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 15.346 ± 0.076 | **14.097 ± 0.212** | 17.022 ± 0.189 | 36.240 ± 2.984 | 42.877 ± 14.896 |
| gm_queen5_5_3.wcsp | 2966.269 ± 73.360 | 3081.591 ± 53.721 | **2055.662 ± 62.887** | 3479.590 ± 41.394 | 6577.947 ± 282.099 |
| lm_batch_likelihood_brackets_4_4d | 11.291 ± 0.167 | 16.820 ± 1.119 | **11.220 ± 0.126** | 22.596 ± 1.865 | 29.806 ± 16.975 |
| lm_batch_likelihood_sentence_3_12d | 17.477 ± 0.350 | 71.002 ± 2.503 | **15.866 ± 0.165** | 53.949 ± 8.086 | 61.283 ± 10.326 |
| lm_batch_likelihood_sentence_4_4d | **12.136 ± 0.320** | 18.852 ± 0.460 | 12.487 ± 0.319 | 24.608 ± 1.152 | 34.240 ± 12.840 |
| nary_matmul_chain_64 | 0.035 ± 0.004 | **0.030 ± 0.000** | 0.038 ± 0.002 | 0.171 ± 0.015 | 0.073 ± 0.042 |
| str_matrix_chain_multiplication_100 | **3.903 ± 0.103** | 4.325 ± 0.164 | 4.932 ± 0.080 | 15.117 ± 1.452 | 12.146 ± 0.496 |
| str_mps_varying_inner_product_200 | **9.233 ± 0.217** | 10.101 ± 0.437 | 9.293 ± 0.241 | 29.168 ± 0.828 | 21.820 ± 3.331 |
| str_nw_mera_closed_120 | **476.693 ± 6.990** | 535.770 ± 12.452 | 650.953 ± 12.246 | 1039.593 ± 20.946 | 945.102 ± 52.984 |
| str_nw_mera_open_26 | 421.782 ± 8.579 | 566.442 ± 12.757 | **399.436 ± 12.664** | 876.523 ± 16.665 | 959.298 ± 47.413 |
| tensornetwork_permutation_focus_step409_316 | **133.843 ± 2.823** | 205.470 ± 4.660 | 230.190 ± 7.525 | 390.578 ± 16.163 | 432.702 ± 26.308 |
| tensornetwork_permutation_light_415 | 157.349 ± 3.001 | **126.956 ± 2.853** | 228.129 ± 3.840 | 398.512 ± 13.735 | 441.043 ± 44.332 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.030 ± 0.014 | 1.025 ± 0.018 | **0.954 ± 0.684** | 2.768 ± 0.460 | 10.889 ± 5.165 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.186 ± 0.009 | 0.173 ± 0.007 | **0.147 ± 0.045** | 0.754 ± 0.022 | 0.687 ± 0.432 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.244 ± 0.012 | 0.238 ± 0.010 | **0.184 ± 0.019** | 0.527 ± 0.055 | 1.976 ± 2.205 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.275 ± 0.023 | 0.237 ± 0.023 | **0.187 ± 0.019** | 0.496 ± 0.033 | 3.802 ± 4.730 |
| bin_elementwise_mul_2048x2048 | 0.618 ± 0.058 | **0.605 ± 0.021** | 5.293 ± 0.213 | 9.819 ± 0.281 | 14.817 ± 1.183 |
| bin_elementwise_mul_512x512 | 0.121 ± 0.002 | **0.118 ± 0.003** | 0.134 ± 0.014 | 0.468 ± 0.045 | 0.312 ± 0.516 |
| bin_matmul_1024 | 16.407 ± 0.106 | 15.990 ± 0.177 | **13.194 ± 0.122** | 31.176 ± 1.034 | 48.582 ± 6.792 |
| bin_matmul_256 | 0.237 ± 0.019 | **0.225 ± 0.017** | 0.257 ± 0.025 | 0.818 ± 0.051 | 0.703 ± 0.256 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.011 ± 0.000 | **0.007 ± 0.000** | 0.025 ± 0.002 | 0.122 ± 0.019 | 0.012 ± 0.003 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.028 ± 0.001 | **0.026 ± 0.002** | 0.111 ± 0.015 | 0.198 ± 0.017 | 0.043 ± 0.003 |
| bin_omeinsum_matmul_10x10 | 0.016 ± 0.000 | **0.011 ± 0.001** | 0.020 ± 0.001 | 0.091 ± 0.008 | 0.022 ± 0.001 |
| bin_outer_product_4096 | 19.865 ± 1.980 | 19.089 ± 0.455 | **16.421 ± 0.373** | 25.685 ± 0.273 | 300.178 ± 33.575 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 15.346 ± 0.076 | **14.097 ± 0.212** | 17.022 ± 0.189 | 36.240 ± 2.984 | 42.877 ± 14.896 |
| gm_queen5_5_3.wcsp | **823.657 ± 24.208** | 906.796 ± 15.451 | 835.522 ± 13.364 | 1461.073 ± 31.163 | 2371.582 ± 123.163 |
| lm_batch_likelihood_brackets_4_4d | 12.332 ± 0.306 | 16.248 ± 0.408 | **11.339 ± 0.275** | 23.965 ± 1.286 | 38.201 ± 1.914 |
| lm_batch_likelihood_sentence_3_12d | 19.697 ± 0.668 | 74.314 ± 4.179 | **16.525 ± 1.543** | 67.089 ± 10.407 | 78.988 ± 16.445 |
| lm_batch_likelihood_sentence_4_4d | **10.702 ± 0.251** | 17.578 ± 0.559 | 11.559 ± 0.173 | 24.385 ± 0.926 | 37.807 ± 11.396 |
| nary_matmul_chain_64 | 0.035 ± 0.004 | **0.030 ± 0.000** | 0.038 ± 0.002 | 0.171 ± 0.015 | 0.073 ± 0.042 |
| str_matrix_chain_multiplication_100 | **4.175 ± 0.091** | 4.666 ± 0.116 | 4.920 ± 0.086 | 15.414 ± 0.733 | 14.875 ± 2.001 |
| str_mps_varying_inner_product_200 | 13.575 ± 0.711 | 14.607 ± 0.743 | **11.328 ± 0.708** | 32.904 ± 0.746 | 20.245 ± 1.937 |
| str_nw_mera_closed_120 | 512.595 ± 12.651 | **483.600 ± 18.594** | 522.524 ± 8.038 | 909.293 ± 11.950 | 760.380 ± 57.885 |
| str_nw_mera_open_26 | 426.419 ± 8.701 | 567.430 ± 13.569 | **421.101 ± 8.150** | 892.771 ± 10.847 | 1000.564 ± 37.465 |
| tensornetwork_permutation_focus_step409_316 | **133.843 ± 2.823** | 205.470 ± 4.660 | 230.190 ± 7.525 | 390.578 ± 16.163 | 432.702 ± 26.308 |
| tensornetwork_permutation_light_415 | 157.349 ± 3.001 | **126.956 ± 2.853** | 228.129 ± 3.840 | 398.512 ± 13.735 | 441.043 ± 44.332 |
