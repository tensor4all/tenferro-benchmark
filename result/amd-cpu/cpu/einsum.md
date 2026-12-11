# CPU Einsum Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`
- Benchmark commit: `51cb06cb13b0f3489c866e5c6c1e9ca2ffa3f03b`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261211_175307/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261211_175307/run.yaml`
- Timestamp: `2026-12-11T17:53:07.481764+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261211_175307`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

### CPU Information

- Model: `AMD EPYC 9V74 80-Core Processor`
- Vendor: `AuthenticAMD`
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

- `data/results/amd-cpu/cpu/einsum/20261211_175307/jax_cpu_t1_20261211_175307.log`
- `data/results/amd-cpu/cpu/einsum/20261211_175307/julia_omeinsum_t1_20261211_175307.log`
- `data/results/amd-cpu/cpu/einsum/20261211_175307/pytorch_cpu_t1_20261211_175307.log`
- `data/results/amd-cpu/cpu/einsum/20261211_175307/tenferro_eager_t1_20261211_175307.log`
- `data/results/amd-cpu/cpu/einsum/20261211_175307/tenferro_trace_t1_20261211_175307.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 4.741 ± 0.034 | **3.198 ± 0.027** | 4.512 ± 0.029 | 4.046 ± 0.080 | 10.467 ± 4.661 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.555 ± 0.025 | **0.441 ± 0.013** | 0.702 ± 0.016 | 0.764 ± 0.037 | 0.973 ± 1.318 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.658 ± 0.019 | 0.656 ± 0.011 | **0.155 ± 0.014** | 0.628 ± 0.022 | 3.128 ± 3.610 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 1.048 ± 0.010 | 0.691 ± 0.013 | **0.166 ± 0.010** | 0.584 ± 0.021 | 5.193 ± 7.292 |
| bin_elementwise_mul_2048x2048 | 2.433 ± 0.144 | **2.347 ± 0.087** | 17.334 ± 0.439 | 19.413 ± 0.729 | 19.564 ± 4.424 |
| bin_elementwise_mul_512x512 | 0.092 ± 0.001 | **0.090 ± 0.001** | 0.107 ± 0.015 | 0.295 ± 0.029 | 0.123 ± 0.887 |
| bin_matmul_1024 | 150.311 ± 1.453 | **51.480 ± 0.340** | 66.586 ± 0.373 | 60.794 ± 0.583 | 75.987 ± 7.835 |
| bin_matmul_256 | 1.221 ± 0.015 | **0.840 ± 0.003** | 1.587 ± 0.013 | 1.068 ± 0.012 | 1.452 ± 0.016 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.011 ± 0.001 | **0.007 ± 0.000** | 0.026 ± 0.004 | 0.164 ± 0.020 | 0.012 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.030 ± 0.001 | **0.029 ± 0.001** | 0.123 ± 0.010 | 0.269 ± 0.030 | 0.052 ± 0.004 |
| bin_omeinsum_matmul_10x10 | 0.016 ± 0.001 | **0.009 ± 0.007** | 0.025 ± 0.001 | 0.132 ± 0.025 | 0.025 ± 0.002 |
| bin_outer_product_4096 | 68.290 ± 1.086 | 66.780 ± 1.057 | **55.316 ± 1.459** | 62.172 ± 0.574 | 342.897 ± 49.602 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 56.297 ± 1.291 | **53.796 ± 0.150** | 68.088 ± 0.345 | 64.111 ± 0.500 | 72.616 ± 9.054 |
| gm_queen5_5_3.wcsp | 6686.962 ± 200.998 | **6419.491 ± 57.718** | 6926.726 ± 65.873 | 9257.505 ± 117.642 | 9850.191 ± 56.971 |
| lm_batch_likelihood_brackets_4_4d | 24.578 ± 0.213 | 32.701 ± 0.870 | 32.465 ± 0.502 | **14.989 ± 0.302** | 35.025 ± 30.013 |
| lm_batch_likelihood_sentence_3_12d | **59.209 ± 1.048** | 97.280 ± 3.102 | 73.042 ± 0.585 | 100.854 ± 1.481 | 87.707 ± 7.516 |
| lm_batch_likelihood_sentence_4_4d | 29.032 ± 0.385 | 35.361 ± 0.381 | 36.050 ± 0.516 | **16.280 ± 0.113** | 34.588 ± 1.059 |
| nary_matmul_chain_64 | 0.041 ± 0.001 | **0.035 ± 0.001** | 0.065 ± 0.005 | 0.148 ± 0.016 | 0.075 ± 0.003 |
| str_matrix_chain_multiplication_100 | **12.135 ± 0.531** | 14.342 ± 0.264 | 18.379 ± 0.200 | 16.130 ± 0.212 | 19.703 ± 0.203 |
| str_mps_varying_inner_product_200 | **16.043 ± 0.223** | 17.041 ± 0.187 | 26.034 ± 0.246 | 25.110 ± 0.150 | 28.410 ± 7.157 |
| str_nw_mera_closed_120 | **1470.326 ± 5.326** | 1551.895 ± 13.394 | 2156.870 ± 6.901 | 2366.281 ± 18.072 | 2058.767 ± 65.189 |
| str_nw_mera_open_26 | **1172.893 ± 6.653** | 1618.158 ± 12.481 | 1357.724 ± 6.139 | 1950.788 ± 16.645 | 1795.037 ± 28.196 |
| tensornetwork_permutation_focus_step409_316 | **326.773 ± 4.012** | 450.912 ± 2.655 | 940.480 ± 6.769 | 815.273 ± 115.733 | 596.609 ± 108.747 |
| tensornetwork_permutation_light_415 | **326.666 ± 3.686** | 365.018 ± 3.027 | 897.436 ± 9.686 | 827.834 ± 183.133 | 605.269 ± 17.689 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 4.741 ± 0.034 | **3.198 ± 0.027** | 4.512 ± 0.029 | 4.046 ± 0.080 | 10.467 ± 4.661 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.555 ± 0.025 | **0.441 ± 0.013** | 0.702 ± 0.016 | 0.764 ± 0.037 | 0.973 ± 1.318 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.658 ± 0.019 | 0.656 ± 0.011 | **0.155 ± 0.014** | 0.628 ± 0.022 | 3.128 ± 3.610 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 1.048 ± 0.010 | 0.691 ± 0.013 | **0.166 ± 0.010** | 0.584 ± 0.021 | 5.193 ± 7.292 |
| bin_elementwise_mul_2048x2048 | 2.433 ± 0.144 | **2.347 ± 0.087** | 17.334 ± 0.439 | 19.413 ± 0.729 | 19.564 ± 4.424 |
| bin_elementwise_mul_512x512 | 0.092 ± 0.001 | **0.090 ± 0.001** | 0.107 ± 0.015 | 0.295 ± 0.029 | 0.123 ± 0.887 |
| bin_matmul_1024 | 150.311 ± 1.453 | **51.480 ± 0.340** | 66.586 ± 0.373 | 60.794 ± 0.583 | 75.987 ± 7.835 |
| bin_matmul_256 | 1.221 ± 0.015 | **0.840 ± 0.003** | 1.587 ± 0.013 | 1.068 ± 0.012 | 1.452 ± 0.016 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.011 ± 0.001 | **0.007 ± 0.000** | 0.026 ± 0.004 | 0.164 ± 0.020 | 0.012 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.030 ± 0.001 | **0.029 ± 0.001** | 0.123 ± 0.010 | 0.269 ± 0.030 | 0.052 ± 0.004 |
| bin_omeinsum_matmul_10x10 | 0.016 ± 0.001 | **0.009 ± 0.007** | 0.025 ± 0.001 | 0.132 ± 0.025 | 0.025 ± 0.002 |
| bin_outer_product_4096 | 68.290 ± 1.086 | 66.780 ± 1.057 | **55.316 ± 1.459** | 62.172 ± 0.574 | 342.897 ± 49.602 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 56.297 ± 1.291 | **53.796 ± 0.150** | 68.088 ± 0.345 | 64.111 ± 0.500 | 72.616 ± 9.054 |
| gm_queen5_5_3.wcsp | **2328.684 ± 13.532** | 2459.668 ± 20.452 | 2914.893 ± 31.425 | 3050.162 ± 25.790 | 3650.154 ± 95.158 |
| lm_batch_likelihood_brackets_4_4d | 27.432 ± 0.114 | 30.660 ± 0.271 | 35.656 ± 0.797 | **14.806 ± 0.250** | 36.786 ± 12.922 |
| lm_batch_likelihood_sentence_3_12d | **61.293 ± 0.919** | 118.955 ± 0.967 | 78.592 ± 1.626 | 133.598 ± 1.194 | 99.705 ± 48.934 |
| lm_batch_likelihood_sentence_4_4d | 26.938 ± 0.404 | 35.493 ± 0.741 | 38.912 ± 0.939 | **15.695 ± 0.367** | 37.002 ± 43.346 |
| nary_matmul_chain_64 | 0.041 ± 0.001 | **0.035 ± 0.001** | 0.065 ± 0.005 | 0.148 ± 0.016 | 0.075 ± 0.003 |
| str_matrix_chain_multiplication_100 | **15.575 ± 0.272** | 15.816 ± 0.138 | 18.438 ± 0.266 | 16.027 ± 0.223 | 19.771 ± 1.118 |
| str_mps_varying_inner_product_200 | **16.780 ± 0.094** | 17.198 ± 0.202 | 24.966 ± 0.304 | 28.821 ± 0.671 | 29.402 ± 1.640 |
| str_nw_mera_closed_120 | 1454.237 ± 4.640 | **1405.872 ± 19.787** | 1712.481 ± 18.986 | 1951.120 ± 38.827 | 1673.146 ± 41.980 |
| str_nw_mera_open_26 | **1178.832 ± 9.476** | 1626.217 ± 11.610 | 1348.553 ± 6.888 | 2003.848 ± 31.959 | 1781.351 ± 44.479 |
| tensornetwork_permutation_focus_step409_316 | **326.773 ± 4.012** | 450.912 ± 2.655 | 940.480 ± 6.769 | 815.273 ± 115.733 | 596.609 ± 108.747 |
| tensornetwork_permutation_light_415 | **326.666 ± 3.686** | 365.018 ± 3.027 | 897.436 ± 9.686 | 827.834 ± 183.133 | 605.269 ± 17.689 |

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261211_183601/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261211_183601/run.yaml`
- Timestamp: `2026-12-11T18:36:01.957821+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261211_183601`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

### CPU Information

- Model: `AMD EPYC 9V74 80-Core Processor`
- Vendor: `AuthenticAMD`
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

- `data/results/amd-cpu/cpu/einsum/20261211_183601/jax_cpu_t4_20261211_183601.log`
- `data/results/amd-cpu/cpu/einsum/20261211_183601/julia_omeinsum_t4_20261211_183601.log`
- `data/results/amd-cpu/cpu/einsum/20261211_183601/pytorch_cpu_t4_20261211_183601.log`
- `data/results/amd-cpu/cpu/einsum/20261211_183601/tenferro_eager_t4_20261211_183601.log`
- `data/results/amd-cpu/cpu/einsum/20261211_183601/tenferro_trace_t4_20261211_183601.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 2.711 ± 0.051 | **1.971 ± 0.012** | 3.636 ± 3.784 | 2.786 ± 0.705 | 12.582 ± 4.479 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.614 ± 0.016 | 0.479 ± 0.015 | **0.363 ± 0.015** | 0.777 ± 0.063 | 1.005 ± 0.420 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.417 ± 0.016 | 0.415 ± 0.019 | **0.097 ± 0.003** | 0.603 ± 0.016 | 2.086 ± 3.649 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.339 ± 0.013 | 0.418 ± 0.015 | **0.099 ± 0.030** | 0.610 ± 0.016 | 6.546 ± 3.996 |
| bin_elementwise_mul_2048x2048 | 0.965 ± 0.031 | **0.940 ± 0.033** | 6.498 ± 0.459 | 10.783 ± 0.253 | 19.954 ± 3.203 |
| bin_elementwise_mul_512x512 | 0.075 ± 0.008 | **0.072 ± 0.004** | 0.088 ± 0.019 | 0.322 ± 0.027 | 0.125 ± 0.942 |
| bin_matmul_1024 | 57.212 ± 1.715 | **24.904 ± 0.065** | 39.310 ± 0.175 | 33.390 ± 0.499 | 59.048 ± 13.184 |
| bin_matmul_256 | 0.637 ± 0.014 | **0.495 ± 0.014** | 1.087 ± 0.011 | 0.814 ± 0.045 | 1.978 ± 0.861 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.015 ± 0.001 | **0.010 ± 0.000** | 0.036 ± 0.003 | 0.169 ± 0.021 | 0.012 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.039 ± 0.003** | 0.041 ± 0.002 | 0.179 ± 0.019 | 0.244 ± 0.026 | 0.078 ± 0.038 |
| bin_omeinsum_matmul_10x10 | 0.023 ± 0.001 | **0.013 ± 0.000** | 0.037 ± 0.003 | 0.100 ± 0.020 | 0.025 ± 0.001 |
| bin_outer_product_4096 | 22.266 ± 0.378 | 22.009 ± 0.517 | **19.438 ± 0.670** | 31.099 ± 0.566 | 326.456 ± 36.135 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 27.238 ± 0.210 | **26.506 ± 0.072** | 32.863 ± 0.473 | 37.433 ± 4.094 | 47.627 ± 13.560 |
| gm_queen5_5_3.wcsp | 3409.646 ± 42.968 | 4000.026 ± 94.692 | **2913.862 ± 46.336** | 6013.848 ± 88.756 | 9258.668 ± 173.784 |
| lm_batch_likelihood_brackets_4_4d | 18.014 ± 0.200 | 23.470 ± 0.455 | **16.062 ± 0.285** | 22.882 ± 1.338 | 43.578 ± 21.059 |
| lm_batch_likelihood_sentence_3_12d | **32.617 ± 0.503** | 68.707 ± 0.871 | 61.693 ± 2.502 | 51.729 ± 11.113 | 68.707 ± 8.427 |
| lm_batch_likelihood_sentence_4_4d | 19.616 ± 0.428 | 24.388 ± 0.412 | **17.052 ± 0.550** | 23.783 ± 1.394 | 41.696 ± 17.755 |
| nary_matmul_chain_64 | **0.061 ± 0.001** | 0.063 ± 0.001 | 0.081 ± 0.006 | 0.205 ± 0.025 | 0.146 ± 0.050 |
| str_matrix_chain_multiplication_100 | **8.132 ± 0.067** | 9.112 ± 0.105 | 11.430 ± 0.074 | 16.060 ± 0.869 | 16.059 ± 0.587 |
| str_mps_varying_inner_product_200 | 26.742 ± 0.288 | 29.375 ± 0.244 | **26.539 ± 0.984** | 31.843 ± 0.791 | 34.199 ± 3.429 |
| str_nw_mera_closed_120 | **754.385 ± 6.496** | 821.604 ± 10.247 | 1023.743 ± 6.527 | 1168.371 ± 20.977 | 1315.692 ± 83.571 |
| str_nw_mera_open_26 | 674.044 ± 12.152 | 803.674 ± 15.896 | **638.412 ± 14.998** | 954.618 ± 17.374 | 1329.381 ± 53.914 |
| tensornetwork_permutation_focus_step409_316 | **197.148 ± 1.172** | 212.330 ± 2.771 | 371.978 ± 20.042 | 405.730 ± 18.740 | 562.012 ± 50.457 |
| tensornetwork_permutation_light_415 | 199.529 ± 1.110 | **165.705 ± 2.894** | 363.247 ± 12.458 | 418.071 ± 16.530 | 551.975 ± 50.838 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 2.711 ± 0.051 | **1.971 ± 0.012** | 3.636 ± 3.784 | 2.786 ± 0.705 | 12.582 ± 4.479 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.614 ± 0.016 | 0.479 ± 0.015 | **0.363 ± 0.015** | 0.777 ± 0.063 | 1.005 ± 0.420 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.417 ± 0.016 | 0.415 ± 0.019 | **0.097 ± 0.003** | 0.603 ± 0.016 | 2.086 ± 3.649 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.339 ± 0.013 | 0.418 ± 0.015 | **0.099 ± 0.030** | 0.610 ± 0.016 | 6.546 ± 3.996 |
| bin_elementwise_mul_2048x2048 | 0.965 ± 0.031 | **0.940 ± 0.033** | 6.498 ± 0.459 | 10.783 ± 0.253 | 19.954 ± 3.203 |
| bin_elementwise_mul_512x512 | 0.075 ± 0.008 | **0.072 ± 0.004** | 0.088 ± 0.019 | 0.322 ± 0.027 | 0.125 ± 0.942 |
| bin_matmul_1024 | 57.212 ± 1.715 | **24.904 ± 0.065** | 39.310 ± 0.175 | 33.390 ± 0.499 | 59.048 ± 13.184 |
| bin_matmul_256 | 0.637 ± 0.014 | **0.495 ± 0.014** | 1.087 ± 0.011 | 0.814 ± 0.045 | 1.978 ± 0.861 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.015 ± 0.001 | **0.010 ± 0.000** | 0.036 ± 0.003 | 0.169 ± 0.021 | 0.012 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.039 ± 0.003** | 0.041 ± 0.002 | 0.179 ± 0.019 | 0.244 ± 0.026 | 0.078 ± 0.038 |
| bin_omeinsum_matmul_10x10 | 0.023 ± 0.001 | **0.013 ± 0.000** | 0.037 ± 0.003 | 0.100 ± 0.020 | 0.025 ± 0.001 |
| bin_outer_product_4096 | 22.266 ± 0.378 | 22.009 ± 0.517 | **19.438 ± 0.670** | 31.099 ± 0.566 | 326.456 ± 36.135 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 27.238 ± 0.210 | **26.506 ± 0.072** | 32.863 ± 0.473 | 37.433 ± 4.094 | 47.627 ± 13.560 |
| gm_queen5_5_3.wcsp | **1093.104 ± 9.081** | 1170.767 ± 11.466 | 1280.309 ± 25.251 | 2080.882 ± 29.879 | 3333.388 ± 78.978 |
| lm_batch_likelihood_brackets_4_4d | 18.143 ± 0.143 | 22.124 ± 0.239 | **16.688 ± 0.315** | 22.983 ± 0.680 | 47.577 ± 43.772 |
| lm_batch_likelihood_sentence_3_12d | **32.934 ± 0.257** | 65.692 ± 0.982 | 35.345 ± 1.341 | 47.878 ± 1.071 | 99.207 ± 54.730 |
| lm_batch_likelihood_sentence_4_4d | **16.987 ± 0.284** | 24.199 ± 0.220 | 17.946 ± 0.205 | 23.057 ± 0.503 | 48.556 ± 31.698 |
| nary_matmul_chain_64 | **0.061 ± 0.001** | 0.063 ± 0.001 | 0.081 ± 0.006 | 0.205 ± 0.025 | 0.146 ± 0.050 |
| str_matrix_chain_multiplication_100 | **7.844 ± 0.206** | 9.791 ± 0.243 | 11.416 ± 0.062 | 16.694 ± 4.008 | 16.149 ± 1.202 |
| str_mps_varying_inner_product_200 | **28.620 ± 0.388** | 30.699 ± 0.645 | 30.359 ± 0.490 | 34.637 ± 0.837 | 28.908 ± 8.236 |
| str_nw_mera_closed_120 | 788.682 ± 12.796 | **742.903 ± 5.503** | 833.979 ± 13.382 | 946.437 ± 23.005 | 1023.170 ± 60.980 |
| str_nw_mera_open_26 | 684.135 ± 12.525 | 804.418 ± 18.163 | **659.450 ± 14.905** | 980.838 ± 23.024 | 1286.903 ± 51.298 |
| tensornetwork_permutation_focus_step409_316 | **197.148 ± 1.172** | 212.330 ± 2.771 | 371.978 ± 20.042 | 405.730 ± 18.740 | 562.012 ± 50.457 |
| tensornetwork_permutation_light_415 | 199.529 ± 1.110 | **165.705 ± 2.894** | 363.247 ± 12.458 | 418.071 ± 16.530 | 551.975 ± 50.838 |
