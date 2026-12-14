# CPU Einsum Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`
- Benchmark commit: `5a591d6d5cb0ce76d0c8436acd22ea65fc84d021`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261214_175324/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261214_175324/run.yaml`
- Timestamp: `2026-12-14T17:53:24.334637+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261214_175324`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

### CPU Information

- Model: `AMD EPYC 7763 64-Core Processor`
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

- `data/results/amd-cpu/cpu/einsum/20261214_175324/jax_cpu_t1_20261214_175324.log`
- `data/results/amd-cpu/cpu/einsum/20261214_175324/julia_omeinsum_t1_20261214_175324.log`
- `data/results/amd-cpu/cpu/einsum/20261214_175324/pytorch_cpu_t1_20261214_175324.log`
- `data/results/amd-cpu/cpu/einsum/20261214_175324/tenferro_eager_t1_20261214_175324.log`
- `data/results/amd-cpu/cpu/einsum/20261214_175324/tenferro_trace_t1_20261214_175324.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 3.966 ± 0.015 | **2.915 ± 0.013** | 4.069 ± 0.031 | 5.082 ± 1.750 | 9.634 ± 3.805 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.529 ± 0.014 | **0.406 ± 0.011** | 0.660 ± 0.030 | 1.065 ± 0.082 | 0.823 ± 0.977 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.736 ± 0.009 | 0.735 ± 0.010 | **0.203 ± 0.013** | 0.825 ± 0.097 | 3.923 ± 2.196 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.974 ± 0.009 | 0.742 ± 0.023 | **0.202 ± 0.015** | 0.764 ± 0.046 | 5.013 ± 5.583 |
| bin_elementwise_mul_2048x2048 | **1.881 ± 0.162** | 1.902 ± 0.210 | 16.956 ± 0.474 | 18.865 ± 0.563 | 18.641 ± 4.198 |
| bin_elementwise_mul_512x512 | 0.126 ± 0.007 | **0.122 ± 0.001** | 0.144 ± 0.014 | 0.396 ± 0.034 | 0.148 ± 0.809 |
| bin_matmul_1024 | 128.512 ± 0.685 | **47.982 ± 0.218** | 60.467 ± 0.476 | 62.137 ± 1.835 | 70.295 ± 5.892 |
| bin_matmul_256 | 1.104 ± 0.015 | **0.764 ± 0.012** | 1.355 ± 0.011 | 1.158 ± 0.021 | 1.227 ± 0.326 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.010 ± 0.000 | **0.006 ± 0.000** | 0.037 ± 0.006 | 0.195 ± 0.022 | 0.013 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.032 ± 0.000** | 0.034 ± 0.001 | 0.146 ± 0.013 | 0.280 ± 0.057 | 0.052 ± 0.042 |
| bin_omeinsum_matmul_10x10 | 0.017 ± 0.000 | **0.010 ± 0.008** | 0.035 ± 0.003 | 0.146 ± 0.011 | 0.025 ± 0.001 |
| bin_outer_product_4096 | 67.389 ± 0.356 | 65.868 ± 0.991 | **56.024 ± 1.861** | 57.794 ± 0.818 | 319.213 ± 43.352 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 49.877 ± 0.257 | **49.256 ± 0.294** | 62.060 ± 0.445 | 65.886 ± 1.581 | 66.422 ± 8.459 |
| gm_queen5_5_3.wcsp | 6446.231 ± 144.351 | **5975.095 ± 134.301** | 6447.154 ± 89.300 | 8207.835 ± 170.298 | 9342.037 ± 195.146 |
| lm_batch_likelihood_brackets_4_4d | 24.586 ± 0.369 | 34.136 ± 0.622 | 34.326 ± 0.386 | **15.012 ± 0.300** | 34.634 ± 10.600 |
| lm_batch_likelihood_sentence_3_12d | **55.562 ± 0.974** | 99.358 ± 3.090 | 107.492 ± 0.821 | 97.454 ± 3.199 | 78.534 ± 2.534 |
| lm_batch_likelihood_sentence_4_4d | 29.108 ± 0.284 | 36.729 ± 0.688 | 36.200 ± 0.481 | **16.522 ± 0.164** | 34.568 ± 9.753 |
| nary_matmul_chain_64 | 0.044 ± 0.010 | **0.041 ± 0.000** | 0.079 ± 0.005 | 0.197 ± 0.008 | 0.073 ± 0.004 |
| str_matrix_chain_multiplication_100 | **11.361 ± 0.547** | 13.208 ± 0.441 | 15.900 ± 0.378 | 14.482 ± 0.318 | 16.565 ± 0.339 |
| str_mps_varying_inner_product_200 | 14.791 ± 0.312 | **14.657 ± 0.359** | 26.049 ± 0.591 | 23.574 ± 0.770 | 26.010 ± 1.126 |
| str_nw_mera_closed_120 | **1348.652 ± 4.380** | 1408.749 ± 7.677 | 1987.636 ± 29.294 | 2503.618 ± 13.611 | 1883.455 ± 42.364 |
| str_nw_mera_open_26 | **1107.051 ± 7.244** | 1531.053 ± 15.773 | 1241.266 ± 10.458 | 1999.022 ± 18.504 | 1732.957 ± 17.069 |
| tensornetwork_permutation_focus_step409_316 | **317.436 ± 6.266** | 433.490 ± 7.485 | 914.407 ± 9.494 | 1091.112 ± 249.928 | 603.839 ± 33.718 |
| tensornetwork_permutation_light_415 | **308.868 ± 5.836** | 335.979 ± 2.533 | 876.607 ± 6.016 | 1009.461 ± 467.277 | 594.268 ± 14.725 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 3.966 ± 0.015 | **2.915 ± 0.013** | 4.069 ± 0.031 | 5.082 ± 1.750 | 9.634 ± 3.805 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.529 ± 0.014 | **0.406 ± 0.011** | 0.660 ± 0.030 | 1.065 ± 0.082 | 0.823 ± 0.977 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.736 ± 0.009 | 0.735 ± 0.010 | **0.203 ± 0.013** | 0.825 ± 0.097 | 3.923 ± 2.196 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.974 ± 0.009 | 0.742 ± 0.023 | **0.202 ± 0.015** | 0.764 ± 0.046 | 5.013 ± 5.583 |
| bin_elementwise_mul_2048x2048 | **1.881 ± 0.162** | 1.902 ± 0.210 | 16.956 ± 0.474 | 18.865 ± 0.563 | 18.641 ± 4.198 |
| bin_elementwise_mul_512x512 | 0.126 ± 0.007 | **0.122 ± 0.001** | 0.144 ± 0.014 | 0.396 ± 0.034 | 0.148 ± 0.809 |
| bin_matmul_1024 | 128.512 ± 0.685 | **47.982 ± 0.218** | 60.467 ± 0.476 | 62.137 ± 1.835 | 70.295 ± 5.892 |
| bin_matmul_256 | 1.104 ± 0.015 | **0.764 ± 0.012** | 1.355 ± 0.011 | 1.158 ± 0.021 | 1.227 ± 0.326 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.010 ± 0.000 | **0.006 ± 0.000** | 0.037 ± 0.006 | 0.195 ± 0.022 | 0.013 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.032 ± 0.000** | 0.034 ± 0.001 | 0.146 ± 0.013 | 0.280 ± 0.057 | 0.052 ± 0.042 |
| bin_omeinsum_matmul_10x10 | 0.017 ± 0.000 | **0.010 ± 0.008** | 0.035 ± 0.003 | 0.146 ± 0.011 | 0.025 ± 0.001 |
| bin_outer_product_4096 | 67.389 ± 0.356 | 65.868 ± 0.991 | **56.024 ± 1.861** | 57.794 ± 0.818 | 319.213 ± 43.352 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 49.877 ± 0.257 | **49.256 ± 0.294** | 62.060 ± 0.445 | 65.886 ± 1.581 | 66.422 ± 8.459 |
| gm_queen5_5_3.wcsp | 2337.764 ± 17.757 | **2250.189 ± 11.467** | 2497.862 ± 29.409 | 2811.259 ± 14.891 | 3402.784 ± 98.018 |
| lm_batch_likelihood_brackets_4_4d | 27.771 ± 0.218 | 31.152 ± 0.288 | 36.602 ± 0.284 | **14.863 ± 0.497** | 36.371 ± 36.339 |
| lm_batch_likelihood_sentence_3_12d | **57.614 ± 0.779** | 116.313 ± 0.921 | 66.657 ± 1.067 | 125.580 ± 1.622 | 89.820 ± 31.939 |
| lm_batch_likelihood_sentence_4_4d | 26.930 ± 0.314 | 35.345 ± 0.311 | 38.785 ± 0.479 | **15.796 ± 0.380** | 36.192 ± 37.128 |
| nary_matmul_chain_64 | 0.044 ± 0.010 | **0.041 ± 0.000** | 0.079 ± 0.005 | 0.197 ± 0.008 | 0.073 ± 0.004 |
| str_matrix_chain_multiplication_100 | 14.441 ± 0.516 | **13.579 ± 0.262** | 16.062 ± 0.160 | 14.652 ± 0.511 | 16.862 ± 0.860 |
| str_mps_varying_inner_product_200 | 15.625 ± 0.172 | **15.486 ± 0.245** | 25.482 ± 0.536 | 23.532 ± 0.942 | 25.502 ± 1.760 |
| str_nw_mera_closed_120 | 1351.003 ± 8.362 | **1297.287 ± 22.525** | 1545.080 ± 13.237 | 2097.161 ± 13.310 | 1526.969 ± 23.126 |
| str_nw_mera_open_26 | **1099.499 ± 13.716** | 1505.080 ± 15.658 | 1292.218 ± 7.431 | 2033.939 ± 26.499 | 1636.724 ± 33.698 |
| tensornetwork_permutation_focus_step409_316 | **317.436 ± 6.266** | 433.490 ± 7.485 | 914.407 ± 9.494 | 1091.112 ± 249.928 | 603.839 ± 33.718 |
| tensornetwork_permutation_light_415 | **308.868 ± 5.836** | 335.979 ± 2.533 | 876.607 ± 6.016 | 1009.461 ± 467.277 | 594.268 ± 14.725 |

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261214_183503/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261214_183503/run.yaml`
- Timestamp: `2026-12-14T18:35:03.129362+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261214_183503`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

### CPU Information

- Model: `AMD EPYC 7763 64-Core Processor`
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

- `data/results/amd-cpu/cpu/einsum/20261214_183503/jax_cpu_t4_20261214_183503.log`
- `data/results/amd-cpu/cpu/einsum/20261214_183503/julia_omeinsum_t4_20261214_183503.log`
- `data/results/amd-cpu/cpu/einsum/20261214_183503/pytorch_cpu_t4_20261214_183503.log`
- `data/results/amd-cpu/cpu/einsum/20261214_183503/tenferro_eager_t4_20261214_183503.log`
- `data/results/amd-cpu/cpu/einsum/20261214_183503/tenferro_trace_t4_20261214_183503.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 2.415 ± 0.031 | **1.727 ± 0.018** | 2.281 ± 0.064 | 2.844 ± 0.588 | 12.001 ± 5.860 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.591 ± 0.020 | 0.452 ± 0.015 | **0.374 ± 0.013** | 0.837 ± 0.012 | 0.896 ± 1.103 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.436 ± 0.015 | 0.430 ± 0.016 | **0.204 ± 0.009** | 0.443 ± 0.023 | 3.869 ± 3.212 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.300 ± 0.020 | 0.434 ± 0.017 | **0.206 ± 0.015** | 0.450 ± 0.027 | 5.949 ± 3.512 |
| bin_elementwise_mul_2048x2048 | 0.766 ± 0.039 | **0.757 ± 0.016** | 5.908 ± 0.194 | 9.575 ± 0.312 | 19.265 ± 0.608 |
| bin_elementwise_mul_512x512 | **0.147 ± 0.002** | 0.152 ± 0.032 | 0.168 ± 0.020 | 0.391 ± 0.021 | 0.186 ± 0.763 |
| bin_matmul_1024 | 49.972 ± 1.128 | **22.918 ± 0.106** | 35.802 ± 0.236 | 35.860 ± 0.512 | 50.735 ± 9.050 |
| bin_matmul_256 | 0.570 ± 0.018 | **0.454 ± 0.012** | 0.856 ± 0.007 | 0.849 ± 0.063 | 0.946 ± 0.024 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.016 ± 0.001 | **0.010 ± 0.000** | 0.052 ± 0.006 | 0.207 ± 0.018 | 0.013 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.049 ± 0.005** | 0.050 ± 0.004 | 0.226 ± 0.018 | 0.263 ± 0.021 | 0.051 ± 0.017 |
| bin_omeinsum_matmul_10x10 | 0.026 ± 0.002 | **0.014 ± 0.001** | 0.048 ± 0.010 | 0.153 ± 0.027 | 0.026 ± 0.002 |
| bin_outer_product_4096 | 22.479 ± 0.301 | 22.536 ± 0.322 | **19.304 ± 0.463** | 29.991 ± 0.408 | 313.326 ± 34.893 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 24.397 ± 0.131 | **23.862 ± 0.142** | 30.649 ± 0.306 | 38.945 ± 1.954 | 43.991 ± 9.359 |
| gm_queen5_5_3.wcsp | 3140.969 ± 61.886 | 3955.075 ± 25.817 | **2685.555 ± 38.353** | 5313.669 ± 73.228 | 8761.651 ± 314.996 |
| lm_batch_likelihood_brackets_4_4d | 17.436 ± 0.181 | 23.731 ± 0.192 | **16.743 ± 0.674** | 22.966 ± 1.144 | 43.039 ± 18.237 |
| lm_batch_likelihood_sentence_3_12d | **29.338 ± 0.247** | 54.063 ± 0.743 | 57.953 ± 1.290 | 53.566 ± 7.598 | 66.103 ± 15.136 |
| lm_batch_likelihood_sentence_4_4d | 19.164 ± 0.107 | 24.455 ± 0.432 | **17.231 ± 0.174** | 23.674 ± 1.655 | 44.810 ± 10.263 |
| nary_matmul_chain_64 | **0.066 ± 0.001** | **0.066 ± 0.001** | 0.100 ± 0.023 | 0.197 ± 0.016 | 0.142 ± 0.045 |
| str_matrix_chain_multiplication_100 | **7.486 ± 0.174** | 8.958 ± 0.189 | 10.839 ± 0.183 | 15.525 ± 1.832 | 14.516 ± 11.535 |
| str_mps_varying_inner_product_200 | **25.336 ± 0.311** | 29.821 ± 0.659 | 26.243 ± 0.732 | 31.024 ± 1.075 | 29.551 ± 2.625 |
| str_nw_mera_closed_120 | **677.340 ± 8.619** | 741.379 ± 10.368 | 948.199 ± 13.766 | 1174.435 ± 39.794 | 1187.772 ± 54.224 |
| str_nw_mera_open_26 | 633.995 ± 14.567 | 734.807 ± 13.238 | **589.329 ± 6.712** | 947.049 ± 8.330 | 1206.060 ± 59.643 |
| tensornetwork_permutation_focus_step409_316 | 184.442 ± 0.864 | **181.758 ± 4.521** | 347.386 ± 2.983 | 428.558 ± 55.399 | 544.972 ± 31.760 |
| tensornetwork_permutation_light_415 | 183.670 ± 0.746 | **155.410 ± 7.548** | 344.827 ± 13.699 | 482.084 ± 64.841 | 533.752 ± 38.224 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 2.415 ± 0.031 | **1.727 ± 0.018** | 2.281 ± 0.064 | 2.844 ± 0.588 | 12.001 ± 5.860 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.591 ± 0.020 | 0.452 ± 0.015 | **0.374 ± 0.013** | 0.837 ± 0.012 | 0.896 ± 1.103 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.436 ± 0.015 | 0.430 ± 0.016 | **0.204 ± 0.009** | 0.443 ± 0.023 | 3.869 ± 3.212 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.300 ± 0.020 | 0.434 ± 0.017 | **0.206 ± 0.015** | 0.450 ± 0.027 | 5.949 ± 3.512 |
| bin_elementwise_mul_2048x2048 | 0.766 ± 0.039 | **0.757 ± 0.016** | 5.908 ± 0.194 | 9.575 ± 0.312 | 19.265 ± 0.608 |
| bin_elementwise_mul_512x512 | **0.147 ± 0.002** | 0.152 ± 0.032 | 0.168 ± 0.020 | 0.391 ± 0.021 | 0.186 ± 0.763 |
| bin_matmul_1024 | 49.972 ± 1.128 | **22.918 ± 0.106** | 35.802 ± 0.236 | 35.860 ± 0.512 | 50.735 ± 9.050 |
| bin_matmul_256 | 0.570 ± 0.018 | **0.454 ± 0.012** | 0.856 ± 0.007 | 0.849 ± 0.063 | 0.946 ± 0.024 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.016 ± 0.001 | **0.010 ± 0.000** | 0.052 ± 0.006 | 0.207 ± 0.018 | 0.013 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.049 ± 0.005** | 0.050 ± 0.004 | 0.226 ± 0.018 | 0.263 ± 0.021 | 0.051 ± 0.017 |
| bin_omeinsum_matmul_10x10 | 0.026 ± 0.002 | **0.014 ± 0.001** | 0.048 ± 0.010 | 0.153 ± 0.027 | 0.026 ± 0.002 |
| bin_outer_product_4096 | 22.479 ± 0.301 | 22.536 ± 0.322 | **19.304 ± 0.463** | 29.991 ± 0.408 | 313.326 ± 34.893 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 24.397 ± 0.131 | **23.862 ± 0.142** | 30.649 ± 0.306 | 38.945 ± 1.954 | 43.991 ± 9.359 |
| gm_queen5_5_3.wcsp | **1036.792 ± 9.574** | 1113.819 ± 11.136 | 1102.891 ± 22.859 | 1892.210 ± 27.300 | 3088.046 ± 49.477 |
| lm_batch_likelihood_brackets_4_4d | 18.373 ± 0.272 | 22.553 ± 0.598 | **17.775 ± 0.195** | 22.741 ± 1.534 | 43.947 ± 6.477 |
| lm_batch_likelihood_sentence_3_12d | **30.438 ± 0.413** | 61.769 ± 0.614 | 32.855 ± 0.366 | 49.205 ± 7.234 | 90.186 ± 50.512 |
| lm_batch_likelihood_sentence_4_4d | **17.369 ± 0.127** | 23.900 ± 0.194 | 18.033 ± 0.339 | 23.909 ± 1.006 | 52.606 ± 28.068 |
| nary_matmul_chain_64 | **0.066 ± 0.001** | **0.066 ± 0.001** | 0.100 ± 0.023 | 0.197 ± 0.016 | 0.142 ± 0.045 |
| str_matrix_chain_multiplication_100 | **7.854 ± 0.221** | 9.658 ± 0.282 | 10.708 ± 0.142 | 15.690 ± 2.259 | 14.305 ± 0.560 |
| str_mps_varying_inner_product_200 | 28.453 ± 0.460 | 31.652 ± 0.425 | 27.960 ± 0.498 | 30.682 ± 2.125 | **24.673 ± 10.537** |
| str_nw_mera_closed_120 | 716.989 ± 6.074 | **676.614 ± 8.641** | 776.680 ± 4.992 | 985.991 ± 40.308 | 926.294 ± 51.575 |
| str_nw_mera_open_26 | 634.000 ± 13.876 | 746.650 ± 20.533 | **604.711 ± 15.920** | 999.599 ± 30.446 | 1174.785 ± 76.117 |
| tensornetwork_permutation_focus_step409_316 | 184.442 ± 0.864 | **181.758 ± 4.521** | 347.386 ± 2.983 | 428.558 ± 55.399 | 544.972 ± 31.760 |
| tensornetwork_permutation_light_415 | 183.670 ± 0.746 | **155.410 ± 7.548** | 344.827 ± 13.699 | 482.084 ± 64.841 | 533.752 ± 38.224 |
