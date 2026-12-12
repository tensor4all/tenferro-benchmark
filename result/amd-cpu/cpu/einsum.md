# CPU Einsum Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`
- Benchmark commit: `1a7640c379b12907d848f289271e0f299ee4643e`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261212_175256/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261212_175256/run.yaml`
- Timestamp: `2026-12-12T17:52:56.041847+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261212_175256`.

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

- `data/results/amd-cpu/cpu/einsum/20261212_175256/jax_cpu_t1_20261212_175256.log`
- `data/results/amd-cpu/cpu/einsum/20261212_175256/julia_omeinsum_t1_20261212_175256.log`
- `data/results/amd-cpu/cpu/einsum/20261212_175256/pytorch_cpu_t1_20261212_175256.log`
- `data/results/amd-cpu/cpu/einsum/20261212_175256/tenferro_eager_t1_20261212_175256.log`
- `data/results/amd-cpu/cpu/einsum/20261212_175256/tenferro_trace_t1_20261212_175256.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 2.843 ± 0.026 | **2.422 ± 0.020** | 4.052 ± 0.364 | 3.214 ± 0.071 | 7.844 ± 4.155 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.410 ± 0.015 | **0.318 ± 0.011** | 0.551 ± 0.015 | 0.623 ± 0.018 | 0.572 ± 0.176 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.641 ± 0.018 | 0.627 ± 0.011 | **0.117 ± 0.010** | 0.486 ± 0.024 | 0.706 ± 2.417 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 1.253 ± 0.007 | 0.643 ± 0.010 | **0.124 ± 0.007** | 0.482 ± 0.021 | 4.391 ± 5.305 |
| bin_elementwise_mul_2048x2048 | **1.949 ± 0.077** | 1.951 ± 0.142 | 14.369 ± 0.383 | 16.338 ± 0.289 | 18.127 ± 3.834 |
| bin_elementwise_mul_512x512 | **0.073 ± 0.002** | 0.075 ± 0.001 | 0.080 ± 0.002 | 0.229 ± 0.019 | 0.113 ± 0.902 |
| bin_matmul_1024 | 42.930 ± 0.520 | **38.451 ± 0.269** | 52.311 ± 0.244 | 47.298 ± 0.312 | 54.689 ± 10.046 |
| bin_matmul_256 | 0.667 ± 0.014 | **0.596 ± 0.010** | 1.232 ± 0.010 | 0.874 ± 0.014 | 1.086 ± 0.022 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.009 ± 0.000 | **0.005 ± 0.000** | 0.020 ± 0.001 | 0.130 ± 0.023 | 0.010 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.022 ± 0.000** | **0.022 ± 0.001** | 0.095 ± 0.004 | 0.210 ± 0.020 | 0.068 ± 0.029 |
| bin_omeinsum_matmul_10x10 | 0.013 ± 0.000 | **0.010 ± 0.001** | 0.019 ± 0.001 | 0.103 ± 0.014 | 0.017 ± 0.001 |
| bin_outer_product_4096 | 55.817 ± 1.863 | 54.985 ± 0.225 | **45.366 ± 0.599** | 48.021 ± 1.122 | 268.244 ± 40.738 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 42.680 ± 0.633 | **40.663 ± 0.405** | 54.327 ± 0.371 | 49.055 ± 0.496 | 49.853 ± 4.465 |
| gm_queen5_5_3.wcsp | 5871.230 ± 55.980 | **5208.919 ± 56.910** | 5758.760 ± 39.227 | 6031.434 ± 74.855 | 8226.816 ± 73.450 |
| lm_batch_likelihood_brackets_4_4d | 19.938 ± 0.423 | 27.016 ± 0.551 | 26.723 ± 1.006 | **13.336 ± 0.447** | 30.122 ± 21.154 |
| lm_batch_likelihood_sentence_3_12d | **49.121 ± 1.105** | 75.751 ± 1.142 | 97.250 ± 2.230 | 86.052 ± 1.271 | 71.910 ± 13.577 |
| lm_batch_likelihood_sentence_4_4d | 23.006 ± 0.782 | 29.693 ± 0.894 | 28.629 ± 0.517 | **14.329 ± 0.390** | 27.281 ± 18.119 |
| nary_matmul_chain_64 | 0.030 ± 0.000 | **0.026 ± 0.000** | 0.050 ± 0.019 | 0.116 ± 0.006 | 0.060 ± 0.031 |
| str_matrix_chain_multiplication_100 | **8.865 ± 0.168** | 10.270 ± 0.134 | 15.333 ± 0.105 | 13.379 ± 0.148 | 15.253 ± 0.753 |
| str_mps_varying_inner_product_200 | **11.379 ± 0.557** | 13.721 ± 0.174 | 21.727 ± 0.199 | 20.298 ± 0.225 | 24.500 ± 1.456 |
| str_nw_mera_closed_120 | **1172.651 ± 14.814** | 1230.697 ± 10.537 | 1757.420 ± 16.256 | 1899.957 ± 50.886 | 1760.229 ± 28.987 |
| str_nw_mera_open_26 | **938.272 ± 2.959** | 1275.709 ± 9.502 | 1066.975 ± 5.606 | 1529.497 ± 14.141 | 1591.356 ± 30.149 |
| tensornetwork_permutation_focus_step409_316 | **264.329 ± 1.583** | 348.640 ± 4.188 | 730.626 ± 3.971 | 841.391 ± 159.093 | 504.054 ± 27.384 |
| tensornetwork_permutation_light_415 | **266.605 ± 3.484** | 298.768 ± 3.294 | 702.350 ± 2.403 | 837.679 ± 331.006 | 501.414 ± 11.290 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 2.843 ± 0.026 | **2.422 ± 0.020** | 4.052 ± 0.364 | 3.214 ± 0.071 | 7.844 ± 4.155 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.410 ± 0.015 | **0.318 ± 0.011** | 0.551 ± 0.015 | 0.623 ± 0.018 | 0.572 ± 0.176 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.641 ± 0.018 | 0.627 ± 0.011 | **0.117 ± 0.010** | 0.486 ± 0.024 | 0.706 ± 2.417 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 1.253 ± 0.007 | 0.643 ± 0.010 | **0.124 ± 0.007** | 0.482 ± 0.021 | 4.391 ± 5.305 |
| bin_elementwise_mul_2048x2048 | **1.949 ± 0.077** | 1.951 ± 0.142 | 14.369 ± 0.383 | 16.338 ± 0.289 | 18.127 ± 3.834 |
| bin_elementwise_mul_512x512 | **0.073 ± 0.002** | 0.075 ± 0.001 | 0.080 ± 0.002 | 0.229 ± 0.019 | 0.113 ± 0.902 |
| bin_matmul_1024 | 42.930 ± 0.520 | **38.451 ± 0.269** | 52.311 ± 0.244 | 47.298 ± 0.312 | 54.689 ± 10.046 |
| bin_matmul_256 | 0.667 ± 0.014 | **0.596 ± 0.010** | 1.232 ± 0.010 | 0.874 ± 0.014 | 1.086 ± 0.022 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.009 ± 0.000 | **0.005 ± 0.000** | 0.020 ± 0.001 | 0.130 ± 0.023 | 0.010 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.022 ± 0.000** | **0.022 ± 0.001** | 0.095 ± 0.004 | 0.210 ± 0.020 | 0.068 ± 0.029 |
| bin_omeinsum_matmul_10x10 | 0.013 ± 0.000 | **0.010 ± 0.001** | 0.019 ± 0.001 | 0.103 ± 0.014 | 0.017 ± 0.001 |
| bin_outer_product_4096 | 55.817 ± 1.863 | 54.985 ± 0.225 | **45.366 ± 0.599** | 48.021 ± 1.122 | 268.244 ± 40.738 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 42.680 ± 0.633 | **40.663 ± 0.405** | 54.327 ± 0.371 | 49.055 ± 0.496 | 49.853 ± 4.465 |
| gm_queen5_5_3.wcsp | **1846.072 ± 7.971** | 1999.652 ± 16.409 | 2616.526 ± 78.474 | 2195.287 ± 27.408 | 3012.305 ± 137.341 |
| lm_batch_likelihood_brackets_4_4d | 21.181 ± 0.340 | 24.761 ± 0.286 | 27.956 ± 0.655 | **13.922 ± 1.009** | 23.696 ± 38.886 |
| lm_batch_likelihood_sentence_3_12d | **49.404 ± 0.543** | 98.728 ± 1.193 | 99.881 ± 1.412 | 54.210 ± 0.709 | 100.295 ± 49.234 |
| lm_batch_likelihood_sentence_4_4d | 20.638 ± 0.233 | 28.240 ± 0.819 | 29.546 ± 0.234 | **13.182 ± 0.209** | 23.780 ± 9.907 |
| nary_matmul_chain_64 | 0.030 ± 0.000 | **0.026 ± 0.000** | 0.050 ± 0.019 | 0.116 ± 0.006 | 0.060 ± 0.031 |
| str_matrix_chain_multiplication_100 | **8.974 ± 0.249** | 11.128 ± 0.150 | 15.238 ± 0.108 | 14.444 ± 2.377 | 15.640 ± 8.977 |
| str_mps_varying_inner_product_200 | **12.232 ± 0.118** | 14.004 ± 0.159 | 20.410 ± 0.166 | 23.648 ± 1.305 | 21.807 ± 1.568 |
| str_nw_mera_closed_120 | 1129.815 ± 5.389 | **1092.208 ± 8.940** | 1356.948 ± 12.937 | 1488.063 ± 15.260 | 1411.008 ± 39.871 |
| str_nw_mera_open_26 | **937.556 ± 7.418** | 1283.035 ± 9.311 | 1073.917 ± 10.103 | 1606.276 ± 26.546 | 1544.301 ± 73.346 |
| tensornetwork_permutation_focus_step409_316 | **264.329 ± 1.583** | 348.640 ± 4.188 | 730.626 ± 3.971 | 841.391 ± 159.093 | 504.054 ± 27.384 |
| tensornetwork_permutation_light_415 | **266.605 ± 3.484** | 298.768 ± 3.294 | 702.350 ± 2.403 | 837.679 ± 331.006 | 501.414 ± 11.290 |

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261212_182751/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261212_182751/run.yaml`
- Timestamp: `2026-12-12T18:27:51.559585+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261212_182751`.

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

- `data/results/amd-cpu/cpu/einsum/20261212_182751/jax_cpu_t4_20261212_182751.log`
- `data/results/amd-cpu/cpu/einsum/20261212_182751/julia_omeinsum_t4_20261212_182751.log`
- `data/results/amd-cpu/cpu/einsum/20261212_182751/pytorch_cpu_t4_20261212_182751.log`
- `data/results/amd-cpu/cpu/einsum/20261212_182751/tenferro_eager_t4_20261212_182751.log`
- `data/results/amd-cpu/cpu/einsum/20261212_182751/tenferro_trace_t4_20261212_182751.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.837 ± 0.022 | **1.607 ± 0.009** | 1.922 ± 4.075 | 2.544 ± 0.695 | 9.635 ± 5.542 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.433 ± 0.016 | 0.360 ± 0.011 | **0.290 ± 0.011** | 0.580 ± 0.013 | 0.679 ± 1.357 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.253 ± 0.008 | 0.250 ± 0.010 | **0.076 ± 0.004** | 0.472 ± 0.023 | 2.942 ± 0.824 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.253 ± 0.010 | 0.255 ± 0.010 | **0.078 ± 0.007** | 0.471 ± 0.011 | 6.802 ± 3.789 |
| bin_elementwise_mul_2048x2048 | 0.969 ± 0.074 | **0.894 ± 0.018** | 5.485 ± 0.279 | 8.422 ± 0.170 | 17.369 ± 0.753 |
| bin_elementwise_mul_512x512 | 0.058 ± 0.005 | **0.057 ± 0.002** | 0.061 ± 0.016 | 0.225 ± 0.020 | 0.117 ± 0.808 |
| bin_matmul_1024 | 22.205 ± 1.092 | **18.981 ± 0.038** | 31.748 ± 0.902 | 26.874 ± 1.565 | 39.653 ± 5.064 |
| bin_matmul_256 | 0.398 ± 0.015 | **0.337 ± 0.011** | 0.823 ± 0.012 | 0.630 ± 0.052 | 0.708 ± 0.015 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.012 ± 0.000 | **0.008 ± 0.000** | 0.027 ± 0.004 | 0.130 ± 0.019 | 0.010 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.034 ± 0.001** | 0.036 ± 0.001 | 0.136 ± 0.020 | 0.187 ± 0.019 | 0.040 ± 0.007 |
| bin_omeinsum_matmul_10x10 | 0.027 ± 0.001 | **0.019 ± 0.001** | 0.028 ± 0.001 | 0.081 ± 0.015 | 0.020 ± 0.002 |
| bin_outer_product_4096 | 17.981 ± 0.358 | 17.770 ± 0.463 | **16.016 ± 0.816** | 25.610 ± 2.498 | 257.787 ± 30.247 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 20.613 ± 0.150 | **20.297 ± 0.189** | 26.990 ± 0.448 | 29.512 ± 3.606 | 30.620 ± 11.150 |
| gm_queen5_5_3.wcsp | 2841.704 ± 33.288 | 3130.959 ± 73.991 | **2394.751 ± 34.265** | 3915.488 ± 36.691 | 7559.659 ± 71.851 |
| lm_batch_likelihood_brackets_4_4d | **12.299 ± 0.126** | 17.032 ± 0.150 | 13.489 ± 0.118 | 18.950 ± 1.445 | 34.484 ± 26.032 |
| lm_batch_likelihood_sentence_3_12d | **24.547 ± 0.138** | 39.057 ± 1.001 | 51.164 ± 1.062 | 46.342 ± 4.136 | 67.913 ± 11.594 |
| lm_batch_likelihood_sentence_4_4d | **13.636 ± 0.188** | 17.941 ± 0.228 | 14.356 ± 0.307 | 19.575 ± 1.396 | 30.725 ± 16.496 |
| nary_matmul_chain_64 | **0.047 ± 0.004** | 0.050 ± 0.003 | 0.065 ± 0.002 | 0.159 ± 0.017 | 0.100 ± 0.033 |
| str_matrix_chain_multiplication_100 | **6.098 ± 0.290** | 7.726 ± 0.164 | 9.513 ± 0.093 | 12.989 ± 0.803 | 12.654 ± 2.525 |
| str_mps_varying_inner_product_200 | **10.511 ± 0.205** | 12.989 ± 0.303 | 22.125 ± 0.426 | 25.651 ± 0.442 | 24.166 ± 1.682 |
| str_nw_mera_closed_120 | **577.095 ± 14.552** | 618.643 ± 18.282 | 843.268 ± 9.074 | 932.284 ± 11.661 | 1091.943 ± 50.821 |
| str_nw_mera_open_26 | **510.105 ± 10.736** | 625.211 ± 16.631 | 520.654 ± 12.701 | 784.432 ± 16.605 | 1142.428 ± 14.654 |
| tensornetwork_permutation_focus_step409_316 | **148.695 ± 1.797** | 164.642 ± 4.632 | 294.743 ± 13.512 | 398.721 ± 30.192 | 442.795 ± 17.450 |
| tensornetwork_permutation_light_415 | 167.004 ± 0.464 | **132.907 ± 1.142** | 289.768 ± 5.309 | 411.847 ± 11.805 | 449.960 ± 26.942 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.837 ± 0.022 | **1.607 ± 0.009** | 1.922 ± 4.075 | 2.544 ± 0.695 | 9.635 ± 5.542 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.433 ± 0.016 | 0.360 ± 0.011 | **0.290 ± 0.011** | 0.580 ± 0.013 | 0.679 ± 1.357 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.253 ± 0.008 | 0.250 ± 0.010 | **0.076 ± 0.004** | 0.472 ± 0.023 | 2.942 ± 0.824 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.253 ± 0.010 | 0.255 ± 0.010 | **0.078 ± 0.007** | 0.471 ± 0.011 | 6.802 ± 3.789 |
| bin_elementwise_mul_2048x2048 | 0.969 ± 0.074 | **0.894 ± 0.018** | 5.485 ± 0.279 | 8.422 ± 0.170 | 17.369 ± 0.753 |
| bin_elementwise_mul_512x512 | 0.058 ± 0.005 | **0.057 ± 0.002** | 0.061 ± 0.016 | 0.225 ± 0.020 | 0.117 ± 0.808 |
| bin_matmul_1024 | 22.205 ± 1.092 | **18.981 ± 0.038** | 31.748 ± 0.902 | 26.874 ± 1.565 | 39.653 ± 5.064 |
| bin_matmul_256 | 0.398 ± 0.015 | **0.337 ± 0.011** | 0.823 ± 0.012 | 0.630 ± 0.052 | 0.708 ± 0.015 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.012 ± 0.000 | **0.008 ± 0.000** | 0.027 ± 0.004 | 0.130 ± 0.019 | 0.010 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.034 ± 0.001** | 0.036 ± 0.001 | 0.136 ± 0.020 | 0.187 ± 0.019 | 0.040 ± 0.007 |
| bin_omeinsum_matmul_10x10 | 0.027 ± 0.001 | **0.019 ± 0.001** | 0.028 ± 0.001 | 0.081 ± 0.015 | 0.020 ± 0.002 |
| bin_outer_product_4096 | 17.981 ± 0.358 | 17.770 ± 0.463 | **16.016 ± 0.816** | 25.610 ± 2.498 | 257.787 ± 30.247 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 20.613 ± 0.150 | **20.297 ± 0.189** | 26.990 ± 0.448 | 29.512 ± 3.606 | 30.620 ± 11.150 |
| gm_queen5_5_3.wcsp | **867.393 ± 14.457** | 932.269 ± 4.168 | 1062.428 ± 22.152 | 1541.230 ± 16.263 | 2706.520 ± 62.640 |
| lm_batch_likelihood_brackets_4_4d | **12.500 ± 0.075** | 16.067 ± 0.171 | 14.076 ± 0.174 | 19.061 ± 0.758 | 28.627 ± 2.465 |
| lm_batch_likelihood_sentence_3_12d | **25.000 ± 0.096** | 49.831 ± 0.951 | 30.981 ± 0.228 | 54.517 ± 9.222 | 72.464 ± 44.702 |
| lm_batch_likelihood_sentence_4_4d | **12.232 ± 0.438** | 17.649 ± 0.292 | 14.807 ± 0.148 | 19.525 ± 0.792 | 33.152 ± 13.306 |
| nary_matmul_chain_64 | **0.047 ± 0.004** | 0.050 ± 0.003 | 0.065 ± 0.002 | 0.159 ± 0.017 | 0.100 ± 0.033 |
| str_matrix_chain_multiplication_100 | **6.931 ± 0.165** | 8.207 ± 0.124 | 9.609 ± 0.094 | 13.269 ± 0.756 | 14.679 ± 16.603 |
| str_mps_varying_inner_product_200 | **12.874 ± 0.153** | 14.774 ± 0.205 | 25.317 ± 0.202 | 27.826 ± 0.501 | 21.688 ± 4.914 |
| str_nw_mera_closed_120 | 618.930 ± 9.167 | **577.678 ± 11.584** | 686.238 ± 9.933 | 761.924 ± 24.589 | 853.946 ± 34.127 |
| str_nw_mera_open_26 | **513.300 ± 12.046** | 635.753 ± 24.832 | 531.988 ± 20.463 | 793.171 ± 21.112 | 1070.298 ± 66.181 |
| tensornetwork_permutation_focus_step409_316 | **148.695 ± 1.797** | 164.642 ± 4.632 | 294.743 ± 13.512 | 398.721 ± 30.192 | 442.795 ± 17.450 |
| tensornetwork_permutation_light_415 | 167.004 ± 0.464 | **132.907 ± 1.142** | 289.768 ± 5.309 | 411.847 ± 11.805 | 449.960 ± 26.942 |
