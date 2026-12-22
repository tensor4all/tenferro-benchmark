# CPU Einsum Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`
- Benchmark commit: `dcd254659527b00ccbbbc038304a1217b3a6850a`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261222_175231/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261222_175231/run.yaml`
- Timestamp: `2026-12-22T17:52:31.511205+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261222_175231`.

- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

### CPU Information

- Model: `INTEL(R) XEON(R) PLATINUM 8573C`
- Vendor: `GenuineIntel`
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

- `data/results/amd-cpu/cpu/einsum/20261222_175231/jax_cpu_t1_20261222_175231.log`
- `data/results/amd-cpu/cpu/einsum/20261222_175231/julia_omeinsum_t1_20261222_175231.log`
- `data/results/amd-cpu/cpu/einsum/20261222_175231/pytorch_cpu_t1_20261222_175231.log`
- `data/results/amd-cpu/cpu/einsum/20261222_175231/tenferro_eager_t1_20261222_175231.log`
- `data/results/amd-cpu/cpu/einsum/20261222_175231/tenferro_trace_t1_20261222_175231.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.679 ± 0.038 | **1.651 ± 0.022** | 1.655 ± 0.093 | 4.933 ± 0.311 | 7.997 ± 3.397 |
| bin_batched_matmul_b32_m64_n64_k64 | **0.219 ± 0.012** | 0.224 ± 0.017 | 0.261 ± 0.024 | 0.966 ± 0.034 | 0.659 ± 1.318 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.720 ± 0.065 | 0.731 ± 0.164 | **0.356 ± 0.021** | 0.597 ± 0.017 | 3.136 ± 2.125 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.887 ± 0.014 | 0.679 ± 0.119 | **0.358 ± 0.016** | 0.599 ± 0.027 | 3.981 ± 2.464 |
| bin_elementwise_mul_2048x2048 | 1.510 ± 0.045 | **1.497 ± 0.092** | 10.360 ± 0.271 | 18.657 ± 0.394 | 14.214 ± 2.813 |
| bin_elementwise_mul_512x512 | 0.225 ± 0.012 | **0.215 ± 0.018** | 0.243 ± 0.016 | 0.607 ± 0.031 | 0.270 ± 0.488 |
| bin_matmul_1024 | 25.182 ± 0.564 | 24.707 ± 0.949 | **24.015 ± 0.905** | 67.188 ± 2.300 | 48.724 ± 8.061 |
| bin_matmul_256 | **0.389 ± 0.014** | **0.389 ± 0.015** | 0.447 ± 0.051 | 1.206 ± 0.061 | 0.775 ± 0.127 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.009 ± 0.000 | **0.005 ± 0.001** | 0.021 ± 0.001 | 0.139 ± 0.023 | 0.010 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.026 ± 0.002 | **0.023 ± 0.001** | 0.084 ± 0.005 | 0.197 ± 0.023 | 0.038 ± 0.003 |
| bin_omeinsum_matmul_10x10 | 0.010 ± 0.000 | **0.005 ± 0.000** | 0.017 ± 0.001 | 0.098 ± 0.006 | 0.018 ± 0.001 |
| bin_outer_product_4096 | 54.508 ± 1.547 | 54.258 ± 3.082 | **46.347 ± 0.665** | 49.602 ± 0.951 | 307.232 ± 40.185 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 26.078 ± 0.681 | **24.819 ± 1.168** | 33.790 ± 0.921 | 71.029 ± 0.903 | 43.849 ± 5.429 |
| gm_queen5_5_3.wcsp | 6323.706 ± 44.899 | **4680.838 ± 42.434** | 4757.981 ± 55.062 | 5212.041 ± 38.580 | 7346.444 ± 67.011 |
| lm_batch_likelihood_brackets_4_4d | 20.635 ± 0.248 | 29.051 ± 0.869 | 24.559 ± 0.748 | **15.836 ± 0.181** | 34.696 ± 22.107 |
| lm_batch_likelihood_sentence_3_12d | 35.548 ± 0.486 | 112.492 ± 1.445 | **28.373 ± 0.469** | 84.317 ± 5.213 | 61.727 ± 4.371 |
| lm_batch_likelihood_sentence_4_4d | 22.285 ± 0.101 | 33.135 ± 0.682 | 26.210 ± 0.438 | **19.170 ± 0.676** | 30.881 ± 4.385 |
| nary_matmul_chain_64 | **0.025 ± 0.000** | 0.027 ± 0.001 | 0.041 ± 0.018 | 0.152 ± 0.004 | 0.069 ± 0.030 |
| str_matrix_chain_multiplication_100 | 7.047 ± 0.161 | 7.409 ± 0.266 | **6.865 ± 0.187** | 14.120 ± 0.727 | 11.489 ± 0.554 |
| str_mps_varying_inner_product_200 | 10.313 ± 0.147 | 10.956 ± 0.206 | **8.965 ± 0.230** | 25.646 ± 4.071 | 19.393 ± 1.204 |
| str_nw_mera_closed_120 | **861.509 ± 4.231** | 931.648 ± 3.431 | 1191.666 ± 24.995 | 2342.859 ± 59.304 | 1343.186 ± 39.345 |
| str_nw_mera_open_26 | **718.603 ± 3.207** | 1069.098 ± 7.132 | 788.021 ± 5.862 | 1850.637 ± 62.444 | 1225.850 ± 37.501 |
| tensornetwork_permutation_focus_step409_316 | **230.276 ± 2.132** | 359.629 ± 5.833 | 543.975 ± 3.178 | 693.317 ± 22.940 | 466.995 ± 23.261 |
| tensornetwork_permutation_light_415 | **236.002 ± 2.219** | 266.516 ± 4.530 | 500.482 ± 20.410 | 709.160 ± 16.009 | 473.734 ± 16.773 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.679 ± 0.038 | **1.651 ± 0.022** | 1.655 ± 0.093 | 4.933 ± 0.311 | 7.997 ± 3.397 |
| bin_batched_matmul_b32_m64_n64_k64 | **0.219 ± 0.012** | 0.224 ± 0.017 | 0.261 ± 0.024 | 0.966 ± 0.034 | 0.659 ± 1.318 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.720 ± 0.065 | 0.731 ± 0.164 | **0.356 ± 0.021** | 0.597 ± 0.017 | 3.136 ± 2.125 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.887 ± 0.014 | 0.679 ± 0.119 | **0.358 ± 0.016** | 0.599 ± 0.027 | 3.981 ± 2.464 |
| bin_elementwise_mul_2048x2048 | 1.510 ± 0.045 | **1.497 ± 0.092** | 10.360 ± 0.271 | 18.657 ± 0.394 | 14.214 ± 2.813 |
| bin_elementwise_mul_512x512 | 0.225 ± 0.012 | **0.215 ± 0.018** | 0.243 ± 0.016 | 0.607 ± 0.031 | 0.270 ± 0.488 |
| bin_matmul_1024 | 25.182 ± 0.564 | 24.707 ± 0.949 | **24.015 ± 0.905** | 67.188 ± 2.300 | 48.724 ± 8.061 |
| bin_matmul_256 | **0.389 ± 0.014** | **0.389 ± 0.015** | 0.447 ± 0.051 | 1.206 ± 0.061 | 0.775 ± 0.127 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.009 ± 0.000 | **0.005 ± 0.001** | 0.021 ± 0.001 | 0.139 ± 0.023 | 0.010 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.026 ± 0.002 | **0.023 ± 0.001** | 0.084 ± 0.005 | 0.197 ± 0.023 | 0.038 ± 0.003 |
| bin_omeinsum_matmul_10x10 | 0.010 ± 0.000 | **0.005 ± 0.000** | 0.017 ± 0.001 | 0.098 ± 0.006 | 0.018 ± 0.001 |
| bin_outer_product_4096 | 54.508 ± 1.547 | 54.258 ± 3.082 | **46.347 ± 0.665** | 49.602 ± 0.951 | 307.232 ± 40.185 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 26.078 ± 0.681 | **24.819 ± 1.168** | 33.790 ± 0.921 | 71.029 ± 0.903 | 43.849 ± 5.429 |
| gm_queen5_5_3.wcsp | **1799.221 ± 18.278** | 1802.064 ± 52.230 | 2089.727 ± 73.444 | 2149.639 ± 44.181 | 2752.513 ± 26.296 |
| lm_batch_likelihood_brackets_4_4d | 21.821 ± 0.607 | 20.812 ± 0.769 | 20.571 ± 1.997 | **17.254 ± 0.466** | 33.319 ± 14.589 |
| lm_batch_likelihood_sentence_3_12d | 39.277 ± 2.052 | 108.895 ± 2.456 | **26.811 ± 0.493** | 86.475 ± 3.023 | 111.064 ± 56.532 |
| lm_batch_likelihood_sentence_4_4d | 19.458 ± 0.515 | 28.368 ± 2.105 | 21.170 ± 0.550 | **18.857 ± 1.091** | 33.212 ± 45.060 |
| nary_matmul_chain_64 | **0.025 ± 0.000** | 0.027 ± 0.001 | 0.041 ± 0.018 | 0.152 ± 0.004 | 0.069 ± 0.030 |
| str_matrix_chain_multiplication_100 | 7.145 ± 0.730 | 7.625 ± 0.539 | **5.904 ± 0.151** | 13.962 ± 1.283 | 14.389 ± 0.556 |
| str_mps_varying_inner_product_200 | 11.303 ± 0.189 | 10.417 ± 0.473 | **8.224 ± 0.284** | 22.939 ± 3.363 | 20.633 ± 2.446 |
| str_nw_mera_closed_120 | 809.775 ± 12.202 | **735.267 ± 19.061** | 870.174 ± 15.137 | 2033.673 ± 14.690 | 1103.344 ± 41.976 |
| str_nw_mera_open_26 | **720.111 ± 8.051** | 1041.374 ± 13.774 | 777.010 ± 11.054 | 1915.453 ± 30.000 | 1220.863 ± 64.803 |
| tensornetwork_permutation_focus_step409_316 | **230.276 ± 2.132** | 359.629 ± 5.833 | 543.975 ± 3.178 | 693.317 ± 22.940 | 466.995 ± 23.261 |
| tensornetwork_permutation_light_415 | **236.002 ± 2.219** | 266.516 ± 4.530 | 500.482 ± 20.410 | 709.160 ± 16.009 | 473.734 ± 16.773 |

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261222_182656/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261222_182656/run.yaml`
- Timestamp: `2026-12-22T18:26:56.244846+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261222_182656`.

- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

### CPU Information

- Model: `INTEL(R) XEON(R) PLATINUM 8573C`
- Vendor: `GenuineIntel`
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

- `data/results/amd-cpu/cpu/einsum/20261222_182656/jax_cpu_t4_20261222_182656.log`
- `data/results/amd-cpu/cpu/einsum/20261222_182656/julia_omeinsum_t4_20261222_182656.log`
- `data/results/amd-cpu/cpu/einsum/20261222_182656/pytorch_cpu_t4_20261222_182656.log`
- `data/results/amd-cpu/cpu/einsum/20261222_182656/tenferro_eager_t4_20261222_182656.log`
- `data/results/amd-cpu/cpu/einsum/20261222_182656/tenferro_trace_t4_20261222_182656.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 0.950 ± 0.045 | 0.940 ± 0.027 | **0.884 ± 0.057** | 3.207 ± 0.573 | 10.831 ± 3.497 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.149 ± 0.015 | 0.153 ± 0.005 | **0.136 ± 0.013** | 0.838 ± 0.048 | 0.631 ± 0.507 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.259 ± 0.013 | 0.258 ± 0.015 | **0.200 ± 0.013** | 0.498 ± 0.021 | 2.223 ± 2.663 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.300 ± 0.029 | 0.278 ± 0.014 | **0.204 ± 0.016** | 0.493 ± 0.020 | 5.274 ± 2.646 |
| bin_elementwise_mul_2048x2048 | **0.627 ± 0.040** | 0.644 ± 0.016 | 4.913 ± 0.179 | 9.962 ± 0.352 | 14.548 ± 1.854 |
| bin_elementwise_mul_512x512 | 0.133 ± 0.022 | **0.114 ± 0.001** | 0.180 ± 0.020 | 0.469 ± 0.029 | 0.322 ± 0.527 |
| bin_matmul_1024 | 14.241 ± 0.497 | 15.400 ± 0.740 | **12.441 ± 0.320** | 34.202 ± 0.618 | 36.608 ± 5.780 |
| bin_matmul_256 | **0.199 ± 0.009** | 0.201 ± 0.005 | 0.251 ± 0.017 | 0.840 ± 0.213 | 0.646 ± 0.063 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.011 ± 0.000 | **0.007 ± 0.000** | 0.029 ± 0.001 | 0.142 ± 0.030 | 0.010 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.030 ± 0.001 | **0.028 ± 0.001** | 0.136 ± 0.025 | 0.197 ± 0.039 | 0.041 ± 0.009 |
| bin_omeinsum_matmul_10x10 | 0.017 ± 0.000 | **0.012 ± 0.000** | 0.025 ± 0.000 | 0.098 ± 0.009 | 0.018 ± 0.001 |
| bin_outer_product_4096 | 18.214 ± 0.607 | 19.748 ± 0.506 | **16.888 ± 0.464** | 27.087 ± 1.075 | 297.399 ± 29.454 |
| bin_permuted_r4_abcd_dbef_acef_d32 | **13.030 ± 0.618** | 13.566 ± 0.457 | 16.270 ± 0.351 | 37.920 ± 1.512 | 28.835 ± 8.110 |
| gm_queen5_5_3.wcsp | 3006.940 ± 55.106 | 3394.766 ± 46.691 | **2086.562 ± 28.927** | 3400.559 ± 34.830 | 6854.127 ± 94.984 |
| lm_batch_likelihood_brackets_4_4d | **11.332 ± 0.703** | 16.190 ± 0.580 | 11.870 ± 0.092 | 24.539 ± 1.626 | 39.917 ± 26.432 |
| lm_batch_likelihood_sentence_3_12d | 17.061 ± 0.588 | 69.476 ± 1.217 | **15.504 ± 0.106** | 55.315 ± 3.970 | 56.204 ± 13.790 |
| lm_batch_likelihood_sentence_4_4d | 13.095 ± 0.407 | 17.478 ± 0.845 | **12.375 ± 0.240** | 25.404 ± 1.382 | 30.505 ± 3.686 |
| nary_matmul_chain_64 | 0.038 ± 0.004 | **0.029 ± 0.002** | 0.046 ± 0.001 | 0.191 ± 0.018 | 0.059 ± 0.015 |
| str_matrix_chain_multiplication_100 | **3.812 ± 0.308** | 4.692 ± 0.096 | 4.872 ± 0.108 | 14.730 ± 0.594 | 12.540 ± 0.725 |
| str_mps_varying_inner_product_200 | **9.832 ± 0.699** | 10.744 ± 0.701 | 10.247 ± 0.163 | 30.551 ± 0.759 | 20.763 ± 1.795 |
| str_nw_mera_closed_120 | **436.871 ± 30.314** | 532.305 ± 13.302 | 629.886 ± 10.663 | 1081.509 ± 24.671 | 960.930 ± 63.078 |
| str_nw_mera_open_26 | 414.766 ± 10.776 | 531.789 ± 8.594 | **385.971 ± 5.506** | 897.496 ± 16.139 | 957.053 ± 49.211 |
| tensornetwork_permutation_focus_step409_316 | **132.502 ± 2.319** | 186.742 ± 6.478 | 249.615 ± 5.010 | 376.985 ± 14.713 | 447.588 ± 28.136 |
| tensornetwork_permutation_light_415 | 159.284 ± 5.065 | **118.204 ± 3.300** | 242.837 ± 5.804 | 390.356 ± 13.321 | 438.557 ± 29.406 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 0.950 ± 0.045 | 0.940 ± 0.027 | **0.884 ± 0.057** | 3.207 ± 0.573 | 10.831 ± 3.497 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.149 ± 0.015 | 0.153 ± 0.005 | **0.136 ± 0.013** | 0.838 ± 0.048 | 0.631 ± 0.507 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.259 ± 0.013 | 0.258 ± 0.015 | **0.200 ± 0.013** | 0.498 ± 0.021 | 2.223 ± 2.663 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.300 ± 0.029 | 0.278 ± 0.014 | **0.204 ± 0.016** | 0.493 ± 0.020 | 5.274 ± 2.646 |
| bin_elementwise_mul_2048x2048 | **0.627 ± 0.040** | 0.644 ± 0.016 | 4.913 ± 0.179 | 9.962 ± 0.352 | 14.548 ± 1.854 |
| bin_elementwise_mul_512x512 | 0.133 ± 0.022 | **0.114 ± 0.001** | 0.180 ± 0.020 | 0.469 ± 0.029 | 0.322 ± 0.527 |
| bin_matmul_1024 | 14.241 ± 0.497 | 15.400 ± 0.740 | **12.441 ± 0.320** | 34.202 ± 0.618 | 36.608 ± 5.780 |
| bin_matmul_256 | **0.199 ± 0.009** | 0.201 ± 0.005 | 0.251 ± 0.017 | 0.840 ± 0.213 | 0.646 ± 0.063 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.011 ± 0.000 | **0.007 ± 0.000** | 0.029 ± 0.001 | 0.142 ± 0.030 | 0.010 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.030 ± 0.001 | **0.028 ± 0.001** | 0.136 ± 0.025 | 0.197 ± 0.039 | 0.041 ± 0.009 |
| bin_omeinsum_matmul_10x10 | 0.017 ± 0.000 | **0.012 ± 0.000** | 0.025 ± 0.000 | 0.098 ± 0.009 | 0.018 ± 0.001 |
| bin_outer_product_4096 | 18.214 ± 0.607 | 19.748 ± 0.506 | **16.888 ± 0.464** | 27.087 ± 1.075 | 297.399 ± 29.454 |
| bin_permuted_r4_abcd_dbef_acef_d32 | **13.030 ± 0.618** | 13.566 ± 0.457 | 16.270 ± 0.351 | 37.920 ± 1.512 | 28.835 ± 8.110 |
| gm_queen5_5_3.wcsp | **794.273 ± 9.387** | 893.427 ± 14.787 | 878.423 ± 11.037 | 1424.315 ± 21.814 | 2507.703 ± 49.989 |
| lm_batch_likelihood_brackets_4_4d | 12.932 ± 0.559 | 15.414 ± 0.305 | **11.839 ± 0.172** | 24.504 ± 1.567 | 35.661 ± 5.791 |
| lm_batch_likelihood_sentence_3_12d | 19.490 ± 1.003 | 75.904 ± 1.226 | **15.955 ± 0.399** | 64.117 ± 8.757 | 85.687 ± 68.081 |
| lm_batch_likelihood_sentence_4_4d | **11.731 ± 0.343** | 16.351 ± 0.391 | 12.150 ± 0.216 | 25.339 ± 1.671 | 37.727 ± 10.211 |
| nary_matmul_chain_64 | 0.038 ± 0.004 | **0.029 ± 0.002** | 0.046 ± 0.001 | 0.191 ± 0.018 | 0.059 ± 0.015 |
| str_matrix_chain_multiplication_100 | **4.236 ± 0.247** | 4.708 ± 0.364 | 4.808 ± 0.052 | 14.873 ± 0.945 | 13.078 ± 2.881 |
| str_mps_varying_inner_product_200 | 13.795 ± 0.449 | 14.774 ± 0.190 | **11.553 ± 0.283** | 30.928 ± 0.771 | 18.112 ± 2.457 |
| str_nw_mera_closed_120 | 492.630 ± 24.047 | **479.735 ± 8.517** | 503.459 ± 5.642 | 948.532 ± 10.247 | 707.031 ± 60.181 |
| str_nw_mera_open_26 | 419.407 ± 10.132 | 546.388 ± 10.435 | **392.522 ± 11.862** | 895.232 ± 8.721 | 954.218 ± 36.552 |
| tensornetwork_permutation_focus_step409_316 | **132.502 ± 2.319** | 186.742 ± 6.478 | 249.615 ± 5.010 | 376.985 ± 14.713 | 447.588 ± 28.136 |
| tensornetwork_permutation_light_415 | 159.284 ± 5.065 | **118.204 ± 3.300** | 242.837 ± 5.804 | 390.356 ± 13.321 | 438.557 ± 29.406 |
