# CPU Einsum Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`
- Benchmark commit: `cfae71f79bbca9afe271c243ee961b49200c878b`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261203_175428/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261203_175428/run.yaml`
- Timestamp: `2026-12-03T17:54:28.853115+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261203_175428`.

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

- `data/results/amd-cpu/cpu/einsum/20261203_175428/jax_cpu_t1_20261203_175428.log`
- `data/results/amd-cpu/cpu/einsum/20261203_175428/julia_omeinsum_t1_20261203_175428.log`
- `data/results/amd-cpu/cpu/einsum/20261203_175428/pytorch_cpu_t1_20261203_175428.log`
- `data/results/amd-cpu/cpu/einsum/20261203_175428/tenferro_eager_t1_20261203_175428.log`
- `data/results/amd-cpu/cpu/einsum/20261203_175428/tenferro_trace_t1_20261203_175428.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 5.094 ± 0.137 | **2.925 ± 0.017** | 4.828 ± 0.177 | 4.996 ± 0.132 | 10.746 ± 5.130 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.542 ± 0.059 | **0.412 ± 0.023** | 0.664 ± 0.024 | 0.906 ± 0.120 | 1.112 ± 0.311 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.758 ± 0.014 | 0.738 ± 0.005 | **0.201 ± 0.023** | 0.674 ± 0.044 | 0.984 ± 3.641 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 1.006 ± 0.011 | 0.743 ± 0.012 | **0.210 ± 0.019** | 0.663 ± 0.038 | 6.578 ± 8.265 |
| bin_elementwise_mul_2048x2048 | 2.403 ± 0.155 | **2.195 ± 0.136** | 17.408 ± 0.170 | 18.647 ± 0.254 | 19.515 ± 4.919 |
| bin_elementwise_mul_512x512 | **0.104 ± 0.010** | 0.141 ± 0.015 | 0.145 ± 0.028 | 0.383 ± 0.041 | 0.191 ± 0.031 |
| bin_matmul_1024 | 119.834 ± 0.594 | **48.831 ± 0.480** | 61.904 ± 0.477 | 64.165 ± 0.923 | 73.928 ± 10.668 |
| bin_matmul_256 | 1.273 ± 0.039 | **0.752 ± 0.009** | 1.367 ± 0.025 | 1.223 ± 0.072 | 1.276 ± 0.046 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.010 ± 0.006 | **0.006 ± 0.000** | 0.036 ± 0.004 | 0.215 ± 0.028 | 0.014 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.038 ± 0.007 | **0.033 ± 0.001** | 0.147 ± 0.005 | 0.248 ± 0.026 | 0.087 ± 0.036 |
| bin_omeinsum_matmul_10x10 | 0.017 ± 0.001 | **0.015 ± 0.000** | 0.035 ± 0.004 | 0.155 ± 0.023 | 0.027 ± 0.001 |
| bin_outer_product_4096 | 68.137 ± 0.404 | 66.438 ± 1.063 | **57.306 ± 0.719** | 60.792 ± 0.791 | 320.945 ± 46.920 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 54.050 ± 0.559 | **49.995 ± 0.938** | 63.340 ± 0.515 | 67.211 ± 1.759 | 68.437 ± 8.135 |
| gm_queen5_5_3.wcsp | 6577.618 ± 157.667 | **5786.088 ± 106.538** | 6583.063 ± 71.536 | 8661.384 ± 181.752 | 9540.055 ± 118.726 |
| lm_batch_likelihood_brackets_4_4d | 26.603 ± 0.506 | 34.801 ± 1.321 | 39.487 ± 1.203 | **18.760 ± 0.833** | 36.894 ± 27.521 |
| lm_batch_likelihood_sentence_3_12d | **58.952 ± 2.065** | 101.338 ± 3.079 | 119.781 ± 1.776 | 105.089 ± 2.344 | 74.932 ± 11.670 |
| lm_batch_likelihood_sentence_4_4d | 30.780 ± 0.800 | 36.987 ± 0.599 | 41.370 ± 1.200 | **19.449 ± 1.824** | 36.229 ± 0.631 |
| nary_matmul_chain_64 | 0.042 ± 0.001 | **0.034 ± 0.002** | 0.084 ± 0.016 | 0.199 ± 0.012 | 0.073 ± 0.013 |
| str_matrix_chain_multiplication_100 | **12.162 ± 0.328** | 13.275 ± 0.259 | 17.056 ± 0.940 | 16.351 ± 0.585 | 17.234 ± 0.429 |
| str_mps_varying_inner_product_200 | **15.331 ± 0.324** | 15.647 ± 0.278 | 27.795 ± 0.409 | 24.361 ± 0.328 | 26.860 ± 1.824 |
| str_nw_mera_closed_120 | **1371.344 ± 12.634** | 1458.515 ± 11.274 | 2006.628 ± 17.406 | 2554.519 ± 18.726 | 1925.182 ± 36.847 |
| str_nw_mera_open_26 | **1107.837 ± 7.511** | 1518.881 ± 18.029 | 1267.957 ± 8.801 | 2018.705 ± 12.347 | 1722.175 ± 30.620 |
| tensornetwork_permutation_focus_step409_316 | **307.605 ± 2.461** | 430.588 ± 4.909 | 930.880 ± 6.409 | 887.607 ± 178.832 | 589.301 ± 35.979 |
| tensornetwork_permutation_light_415 | **309.052 ± 2.200** | 353.288 ± 4.380 | 893.306 ± 4.401 | 810.712 ± 124.546 | 595.316 ± 12.855 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 5.094 ± 0.137 | **2.925 ± 0.017** | 4.828 ± 0.177 | 4.996 ± 0.132 | 10.746 ± 5.130 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.542 ± 0.059 | **0.412 ± 0.023** | 0.664 ± 0.024 | 0.906 ± 0.120 | 1.112 ± 0.311 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.758 ± 0.014 | 0.738 ± 0.005 | **0.201 ± 0.023** | 0.674 ± 0.044 | 0.984 ± 3.641 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 1.006 ± 0.011 | 0.743 ± 0.012 | **0.210 ± 0.019** | 0.663 ± 0.038 | 6.578 ± 8.265 |
| bin_elementwise_mul_2048x2048 | 2.403 ± 0.155 | **2.195 ± 0.136** | 17.408 ± 0.170 | 18.647 ± 0.254 | 19.515 ± 4.919 |
| bin_elementwise_mul_512x512 | **0.104 ± 0.010** | 0.141 ± 0.015 | 0.145 ± 0.028 | 0.383 ± 0.041 | 0.191 ± 0.031 |
| bin_matmul_1024 | 119.834 ± 0.594 | **48.831 ± 0.480** | 61.904 ± 0.477 | 64.165 ± 0.923 | 73.928 ± 10.668 |
| bin_matmul_256 | 1.273 ± 0.039 | **0.752 ± 0.009** | 1.367 ± 0.025 | 1.223 ± 0.072 | 1.276 ± 0.046 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.010 ± 0.006 | **0.006 ± 0.000** | 0.036 ± 0.004 | 0.215 ± 0.028 | 0.014 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.038 ± 0.007 | **0.033 ± 0.001** | 0.147 ± 0.005 | 0.248 ± 0.026 | 0.087 ± 0.036 |
| bin_omeinsum_matmul_10x10 | 0.017 ± 0.001 | **0.015 ± 0.000** | 0.035 ± 0.004 | 0.155 ± 0.023 | 0.027 ± 0.001 |
| bin_outer_product_4096 | 68.137 ± 0.404 | 66.438 ± 1.063 | **57.306 ± 0.719** | 60.792 ± 0.791 | 320.945 ± 46.920 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 54.050 ± 0.559 | **49.995 ± 0.938** | 63.340 ± 0.515 | 67.211 ± 1.759 | 68.437 ± 8.135 |
| gm_queen5_5_3.wcsp | 2323.304 ± 49.928 | **2319.352 ± 22.398** | 2628.391 ± 29.589 | 2936.168 ± 18.184 | 3454.671 ± 86.770 |
| lm_batch_likelihood_brackets_4_4d | 29.125 ± 0.355 | 34.369 ± 0.820 | 38.329 ± 0.723 | **16.833 ± 0.710** | 35.655 ± 46.282 |
| lm_batch_likelihood_sentence_3_12d | **60.947 ± 1.328** | 119.443 ± 1.847 | 75.461 ± 4.881 | 136.536 ± 2.630 | 100.302 ± 38.232 |
| lm_batch_likelihood_sentence_4_4d | 29.695 ± 0.301 | 36.895 ± 0.877 | 40.546 ± 0.920 | **17.412 ± 0.762** | 37.416 ± 36.202 |
| nary_matmul_chain_64 | 0.042 ± 0.001 | **0.034 ± 0.002** | 0.084 ± 0.016 | 0.199 ± 0.012 | 0.073 ± 0.013 |
| str_matrix_chain_multiplication_100 | **14.218 ± 0.231** | 14.351 ± 0.446 | 16.521 ± 0.760 | 15.520 ± 0.578 | 17.038 ± 0.997 |
| str_mps_varying_inner_product_200 | **15.666 ± 0.244** | 15.757 ± 0.119 | 26.441 ± 0.533 | 24.970 ± 0.630 | 26.178 ± 1.750 |
| str_nw_mera_closed_120 | 1379.235 ± 11.287 | **1329.456 ± 16.358** | 1621.043 ± 7.567 | 2107.555 ± 8.567 | 1537.650 ± 24.811 |
| str_nw_mera_open_26 | **1116.791 ± 11.013** | 1531.632 ± 9.857 | 1305.875 ± 13.594 | 2074.863 ± 26.141 | 1705.547 ± 27.802 |
| tensornetwork_permutation_focus_step409_316 | **307.605 ± 2.461** | 430.588 ± 4.909 | 930.880 ± 6.409 | 887.607 ± 178.832 | 589.301 ± 35.979 |
| tensornetwork_permutation_light_415 | **309.052 ± 2.200** | 353.288 ± 4.380 | 893.306 ± 4.401 | 810.712 ± 124.546 | 595.316 ± 12.855 |

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261203_183717/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261203_183717/run.yaml`
- Timestamp: `2026-12-03T18:37:17.174632+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261203_183717`.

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

- `data/results/amd-cpu/cpu/einsum/20261203_183717/jax_cpu_t4_20261203_183717.log`
- `data/results/amd-cpu/cpu/einsum/20261203_183717/julia_omeinsum_t4_20261203_183717.log`
- `data/results/amd-cpu/cpu/einsum/20261203_183717/pytorch_cpu_t4_20261203_183717.log`
- `data/results/amd-cpu/cpu/einsum/20261203_183717/tenferro_eager_t4_20261203_183717.log`
- `data/results/amd-cpu/cpu/einsum/20261203_183717/tenferro_trace_t4_20261203_183717.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 2.436 ± 0.040 | **1.743 ± 0.030** | 2.386 ± 0.090 | 3.003 ± 0.651 | 12.328 ± 5.211 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.605 ± 0.015 | 0.461 ± 0.016 | **0.380 ± 0.014** | 0.809 ± 0.029 | 0.962 ± 0.220 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.434 ± 0.019 | 0.432 ± 0.012 | **0.198 ± 0.023** | 0.584 ± 0.015 | 3.858 ± 3.054 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.318 ± 0.026 | 0.450 ± 0.061 | **0.191 ± 0.020** | 0.597 ± 0.019 | 5.593 ± 6.449 |
| bin_elementwise_mul_2048x2048 | 1.067 ± 0.065 | **1.008 ± 0.136** | 6.094 ± 0.222 | 10.184 ± 0.284 | 19.419 ± 0.525 |
| bin_elementwise_mul_512x512 | 0.151 ± 0.029 | **0.134 ± 0.012** | 0.158 ± 0.034 | 0.428 ± 0.037 | 0.213 ± 0.792 |
| bin_matmul_1024 | 44.038 ± 1.159 | **22.976 ± 0.096** | 36.129 ± 0.569 | 36.182 ± 0.701 | 50.672 ± 8.602 |
| bin_matmul_256 | 0.643 ± 0.007 | **0.455 ± 0.017** | 0.864 ± 0.015 | 0.874 ± 0.059 | 0.960 ± 0.066 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.016 ± 0.003 | **0.010 ± 0.000** | 0.053 ± 0.004 | 0.211 ± 0.031 | 0.014 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.049 ± 0.003** | 0.050 ± 0.003 | 0.221 ± 0.006 | 0.258 ± 0.024 | 0.053 ± 0.002 |
| bin_omeinsum_matmul_10x10 | 0.027 ± 0.004 | **0.014 ± 0.001** | 0.049 ± 0.004 | 0.150 ± 0.041 | 0.027 ± 0.001 |
| bin_outer_product_4096 | 22.898 ± 0.247 | 22.867 ± 1.422 | **19.044 ± 0.288** | 30.448 ± 0.555 | 309.993 ± 35.655 |
| bin_permuted_r4_abcd_dbef_acef_d32 | **24.639 ± 0.143** | 38.743 ± 4.753 | 30.771 ± 0.396 | 40.073 ± 3.895 | 42.318 ± 7.162 |
| gm_queen5_5_3.wcsp | 3255.691 ± 33.827 | 3996.736 ± 41.316 | **2790.301 ± 24.750** | 5607.315 ± 114.566 | 8990.934 ± 142.447 |
| lm_batch_likelihood_brackets_4_4d | 18.021 ± 0.510 | 24.246 ± 0.280 | **17.401 ± 0.785** | 24.057 ± 0.641 | 45.289 ± 27.447 |
| lm_batch_likelihood_sentence_3_12d | **30.101 ± 0.462** | 55.965 ± 0.836 | 60.124 ± 1.494 | 52.960 ± 7.020 | 79.896 ± 24.504 |
| lm_batch_likelihood_sentence_4_4d | 19.773 ± 0.291 | 24.521 ± 0.356 | **18.298 ± 0.473** | 23.932 ± 1.629 | 40.901 ± 7.238 |
| nary_matmul_chain_64 | 0.066 ± 0.001 | **0.065 ± 0.001** | 0.093 ± 0.006 | 0.201 ± 0.013 | 0.147 ± 0.064 |
| str_matrix_chain_multiplication_100 | **7.763 ± 0.267** | 9.448 ± 0.409 | 11.032 ± 0.156 | 16.048 ± 1.858 | 14.880 ± 0.513 |
| str_mps_varying_inner_product_200 | **25.754 ± 0.223** | 29.758 ± 0.667 | 26.465 ± 1.291 | 31.286 ± 0.723 | 26.022 ± 3.233 |
| str_nw_mera_closed_120 | **687.565 ± 6.323** | 754.620 ± 16.304 | 971.077 ± 7.467 | 1185.146 ± 40.646 | 1285.394 ± 125.760 |
| str_nw_mera_open_26 | 630.126 ± 16.373 | 750.866 ± 18.802 | **605.526 ± 10.261** | 956.723 ± 13.763 | 1307.971 ± 40.776 |
| tensornetwork_permutation_focus_step409_316 | 187.483 ± 1.700 | **187.390 ± 3.995** | 352.686 ± 7.762 | 400.971 ± 13.389 | 571.253 ± 23.624 |
| tensornetwork_permutation_light_415 | 188.936 ± 1.676 | **159.178 ± 2.093** | 348.330 ± 9.878 | 424.428 ± 14.343 | 564.788 ± 23.282 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 2.436 ± 0.040 | **1.743 ± 0.030** | 2.386 ± 0.090 | 3.003 ± 0.651 | 12.328 ± 5.211 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.605 ± 0.015 | 0.461 ± 0.016 | **0.380 ± 0.014** | 0.809 ± 0.029 | 0.962 ± 0.220 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.434 ± 0.019 | 0.432 ± 0.012 | **0.198 ± 0.023** | 0.584 ± 0.015 | 3.858 ± 3.054 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.318 ± 0.026 | 0.450 ± 0.061 | **0.191 ± 0.020** | 0.597 ± 0.019 | 5.593 ± 6.449 |
| bin_elementwise_mul_2048x2048 | 1.067 ± 0.065 | **1.008 ± 0.136** | 6.094 ± 0.222 | 10.184 ± 0.284 | 19.419 ± 0.525 |
| bin_elementwise_mul_512x512 | 0.151 ± 0.029 | **0.134 ± 0.012** | 0.158 ± 0.034 | 0.428 ± 0.037 | 0.213 ± 0.792 |
| bin_matmul_1024 | 44.038 ± 1.159 | **22.976 ± 0.096** | 36.129 ± 0.569 | 36.182 ± 0.701 | 50.672 ± 8.602 |
| bin_matmul_256 | 0.643 ± 0.007 | **0.455 ± 0.017** | 0.864 ± 0.015 | 0.874 ± 0.059 | 0.960 ± 0.066 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.016 ± 0.003 | **0.010 ± 0.000** | 0.053 ± 0.004 | 0.211 ± 0.031 | 0.014 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.049 ± 0.003** | 0.050 ± 0.003 | 0.221 ± 0.006 | 0.258 ± 0.024 | 0.053 ± 0.002 |
| bin_omeinsum_matmul_10x10 | 0.027 ± 0.004 | **0.014 ± 0.001** | 0.049 ± 0.004 | 0.150 ± 0.041 | 0.027 ± 0.001 |
| bin_outer_product_4096 | 22.898 ± 0.247 | 22.867 ± 1.422 | **19.044 ± 0.288** | 30.448 ± 0.555 | 309.993 ± 35.655 |
| bin_permuted_r4_abcd_dbef_acef_d32 | **24.639 ± 0.143** | 38.743 ± 4.753 | 30.771 ± 0.396 | 40.073 ± 3.895 | 42.318 ± 7.162 |
| gm_queen5_5_3.wcsp | **1060.742 ± 17.906** | 1128.969 ± 11.423 | 1156.344 ± 19.181 | 1938.178 ± 47.353 | 3209.259 ± 67.376 |
| lm_batch_likelihood_brackets_4_4d | **18.527 ± 0.236** | 22.876 ± 0.371 | 71.883 ± 15.790 | 25.693 ± 1.926 | 46.629 ± 5.760 |
| lm_batch_likelihood_sentence_3_12d | **30.842 ± 0.406** | 70.597 ± 0.989 | 34.698 ± 1.414 | 51.678 ± 5.750 | 117.471 ± 86.035 |
| lm_batch_likelihood_sentence_4_4d | **17.917 ± 0.534** | 24.210 ± 0.376 | 18.730 ± 0.494 | 25.746 ± 2.140 | 66.663 ± 37.929 |
| nary_matmul_chain_64 | 0.066 ± 0.001 | **0.065 ± 0.001** | 0.093 ± 0.006 | 0.201 ± 0.013 | 0.147 ± 0.064 |
| str_matrix_chain_multiplication_100 | **8.667 ± 0.171** | 10.062 ± 0.253 | 11.123 ± 0.124 | 15.966 ± 1.247 | 14.840 ± 0.291 |
| str_mps_varying_inner_product_200 | **28.381 ± 0.475** | 31.554 ± 0.188 | 29.125 ± 0.749 | 32.853 ± 1.401 | 30.631 ± 7.060 |
| str_nw_mera_closed_120 | 726.313 ± 8.255 | **678.577 ± 12.230** | 783.977 ± 11.701 | 985.888 ± 37.464 | 949.054 ± 69.914 |
| str_nw_mera_open_26 | 640.589 ± 11.572 | 745.930 ± 20.617 | **622.347 ± 11.371** | 991.433 ± 25.935 | 1282.000 ± 46.739 |
| tensornetwork_permutation_focus_step409_316 | 187.483 ± 1.700 | **187.390 ± 3.995** | 352.686 ± 7.762 | 400.971 ± 13.389 | 571.253 ± 23.624 |
| tensornetwork_permutation_light_415 | 188.936 ± 1.676 | **159.178 ± 2.093** | 348.330 ± 9.878 | 424.428 ± 14.343 | 564.788 ± 23.282 |
