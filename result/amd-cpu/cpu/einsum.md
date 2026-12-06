# CPU Einsum Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`
- Benchmark commit: `5e76f604ed0b43923dbf3ee8aac410ceab682b51`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261206_175217/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261206_175217/run.yaml`
- Timestamp: `2026-12-06T17:52:17.155795+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261206_175217`.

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

- `data/results/amd-cpu/cpu/einsum/20261206_175217/jax_cpu_t1_20261206_175217.log`
- `data/results/amd-cpu/cpu/einsum/20261206_175217/julia_omeinsum_t1_20261206_175217.log`
- `data/results/amd-cpu/cpu/einsum/20261206_175217/pytorch_cpu_t1_20261206_175217.log`
- `data/results/amd-cpu/cpu/einsum/20261206_175217/tenferro_eager_t1_20261206_175217.log`
- `data/results/amd-cpu/cpu/einsum/20261206_175217/tenferro_trace_t1_20261206_175217.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 4.006 ± 0.026 | **2.920 ± 0.007** | 4.271 ± 0.232 | 4.325 ± 0.093 | 9.723 ± 3.622 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.523 ± 0.014 | **0.408 ± 0.017** | 0.660 ± 0.032 | 0.840 ± 0.022 | 1.522 ± 1.218 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.736 ± 0.009 | 0.734 ± 0.012 | **0.229 ± 0.034** | 0.599 ± 0.023 | 3.898 ± 2.535 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.987 ± 0.011 | 0.745 ± 0.018 | **0.217 ± 0.031** | 0.600 ± 0.023 | 4.958 ± 5.366 |
| bin_elementwise_mul_2048x2048 | 2.061 ± 0.171 | **1.871 ± 0.098** | 16.645 ± 0.306 | 18.162 ± 0.302 | 19.140 ± 4.701 |
| bin_elementwise_mul_512x512 | **0.125 ± 0.016** | 0.126 ± 0.004 | 0.155 ± 0.018 | 0.392 ± 0.027 | 0.169 ± 0.766 |
| bin_matmul_1024 | 129.760 ± 1.320 | **48.187 ± 0.246** | 60.211 ± 0.491 | 62.788 ± 1.936 | 69.364 ± 8.758 |
| bin_matmul_256 | 1.149 ± 0.037 | **0.757 ± 0.015** | 1.346 ± 0.022 | 1.153 ± 0.023 | 1.248 ± 0.062 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.010 ± 0.001 | **0.006 ± 0.000** | 0.035 ± 0.002 | 0.208 ± 0.021 | 0.013 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.034 ± 0.001 | **0.032 ± 0.001** | 0.142 ± 0.007 | 0.229 ± 0.028 | 0.050 ± 0.051 |
| bin_omeinsum_matmul_10x10 | 0.017 ± 0.000 | **0.009 ± 0.000** | 0.033 ± 0.004 | 0.146 ± 0.019 | 0.024 ± 0.003 |
| bin_outer_product_4096 | 66.125 ± 0.769 | 64.745 ± 0.496 | **56.079 ± 0.386** | 58.211 ± 2.068 | 315.443 ± 42.253 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 51.465 ± 1.477 | **48.808 ± 0.232** | 61.764 ± 0.372 | 66.504 ± 3.079 | 68.047 ± 5.646 |
| gm_queen5_5_3.wcsp | 6133.554 ± 117.154 | **5598.176 ± 116.158** | 6318.354 ± 56.929 | 8329.709 ± 167.462 | 9230.731 ± 168.340 |
| lm_batch_likelihood_brackets_4_4d | 24.419 ± 0.851 | 33.218 ± 0.636 | 35.434 ± 1.021 | **15.368 ± 0.346** | 40.899 ± 30.771 |
| lm_batch_likelihood_sentence_3_12d | **54.639 ± 0.356** | 93.028 ± 1.887 | 108.696 ± 2.185 | 97.204 ± 3.350 | 78.011 ± 7.303 |
| lm_batch_likelihood_sentence_4_4d | 28.793 ± 0.483 | 35.396 ± 0.364 | 36.704 ± 1.364 | **17.480 ± 0.885** | 35.260 ± 1.062 |
| nary_matmul_chain_64 | 0.057 ± 0.014 | **0.034 ± 0.000** | 0.078 ± 0.005 | 0.194 ± 0.015 | 0.077 ± 0.013 |
| str_matrix_chain_multiplication_100 | **11.990 ± 0.195** | 13.076 ± 0.430 | 16.047 ± 0.233 | 15.114 ± 0.378 | 16.678 ± 0.391 |
| str_mps_varying_inner_product_200 | **12.932 ± 0.125** | 15.412 ± 0.499 | 26.097 ± 0.299 | 23.541 ± 0.427 | 26.216 ± 1.470 |
| str_nw_mera_closed_120 | **1336.052 ± 3.080** | 1405.138 ± 10.241 | 1982.513 ± 19.355 | 2525.046 ± 18.997 | 1880.992 ± 26.627 |
| str_nw_mera_open_26 | **1087.351 ± 14.935** | 1473.761 ± 13.102 | 1216.929 ± 8.718 | 1995.785 ± 24.678 | 1669.012 ± 38.631 |
| tensornetwork_permutation_focus_step409_316 | **296.985 ± 2.675** | 429.224 ± 10.555 | 881.696 ± 7.009 | 696.979 ± 5.523 | 594.178 ± 81.369 |
| tensornetwork_permutation_light_415 | **289.993 ± 2.036** | 355.925 ± 3.276 | 842.363 ± 6.036 | 764.932 ± 25.040 | 578.227 ± 27.781 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 4.006 ± 0.026 | **2.920 ± 0.007** | 4.271 ± 0.232 | 4.325 ± 0.093 | 9.723 ± 3.622 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.523 ± 0.014 | **0.408 ± 0.017** | 0.660 ± 0.032 | 0.840 ± 0.022 | 1.522 ± 1.218 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.736 ± 0.009 | 0.734 ± 0.012 | **0.229 ± 0.034** | 0.599 ± 0.023 | 3.898 ± 2.535 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.987 ± 0.011 | 0.745 ± 0.018 | **0.217 ± 0.031** | 0.600 ± 0.023 | 4.958 ± 5.366 |
| bin_elementwise_mul_2048x2048 | 2.061 ± 0.171 | **1.871 ± 0.098** | 16.645 ± 0.306 | 18.162 ± 0.302 | 19.140 ± 4.701 |
| bin_elementwise_mul_512x512 | **0.125 ± 0.016** | 0.126 ± 0.004 | 0.155 ± 0.018 | 0.392 ± 0.027 | 0.169 ± 0.766 |
| bin_matmul_1024 | 129.760 ± 1.320 | **48.187 ± 0.246** | 60.211 ± 0.491 | 62.788 ± 1.936 | 69.364 ± 8.758 |
| bin_matmul_256 | 1.149 ± 0.037 | **0.757 ± 0.015** | 1.346 ± 0.022 | 1.153 ± 0.023 | 1.248 ± 0.062 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.010 ± 0.001 | **0.006 ± 0.000** | 0.035 ± 0.002 | 0.208 ± 0.021 | 0.013 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.034 ± 0.001 | **0.032 ± 0.001** | 0.142 ± 0.007 | 0.229 ± 0.028 | 0.050 ± 0.051 |
| bin_omeinsum_matmul_10x10 | 0.017 ± 0.000 | **0.009 ± 0.000** | 0.033 ± 0.004 | 0.146 ± 0.019 | 0.024 ± 0.003 |
| bin_outer_product_4096 | 66.125 ± 0.769 | 64.745 ± 0.496 | **56.079 ± 0.386** | 58.211 ± 2.068 | 315.443 ± 42.253 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 51.465 ± 1.477 | **48.808 ± 0.232** | 61.764 ± 0.372 | 66.504 ± 3.079 | 68.047 ± 5.646 |
| gm_queen5_5_3.wcsp | **2212.438 ± 13.978** | 2230.646 ± 18.531 | 2495.979 ± 21.345 | 2910.016 ± 34.702 | 3375.925 ± 57.192 |
| lm_batch_likelihood_brackets_4_4d | 27.753 ± 0.413 | 31.410 ± 0.470 | 36.480 ± 0.495 | **15.564 ± 0.253** | 35.595 ± 45.311 |
| lm_batch_likelihood_sentence_3_12d | **57.698 ± 2.361** | 113.594 ± 1.004 | 113.884 ± 1.936 | 132.044 ± 5.114 | 117.729 ± 41.492 |
| lm_batch_likelihood_sentence_4_4d | 28.514 ± 0.702 | 36.232 ± 0.397 | 38.519 ± 0.676 | **16.672 ± 0.637** | 37.305 ± 35.648 |
| nary_matmul_chain_64 | 0.057 ± 0.014 | **0.034 ± 0.000** | 0.078 ± 0.005 | 0.194 ± 0.015 | 0.077 ± 0.013 |
| str_matrix_chain_multiplication_100 | **11.305 ± 0.604** | 13.801 ± 1.034 | 16.043 ± 0.214 | 15.342 ± 0.576 | 16.808 ± 0.944 |
| str_mps_varying_inner_product_200 | **14.651 ± 0.250** | 15.519 ± 0.267 | 25.916 ± 0.265 | 24.395 ± 0.778 | 25.436 ± 2.380 |
| str_nw_mera_closed_120 | 1321.253 ± 8.850 | **1277.080 ± 29.622** | 1535.301 ± 5.604 | 2114.962 ± 49.604 | 1508.169 ± 35.059 |
| str_nw_mera_open_26 | **1075.412 ± 5.105** | 1479.130 ± 16.434 | 1245.404 ± 8.763 | 2050.642 ± 28.890 | 1636.904 ± 112.177 |
| tensornetwork_permutation_focus_step409_316 | **296.985 ± 2.675** | 429.224 ± 10.555 | 881.696 ± 7.009 | 696.979 ± 5.523 | 594.178 ± 81.369 |
| tensornetwork_permutation_light_415 | **289.993 ± 2.036** | 355.925 ± 3.276 | 842.363 ± 6.036 | 764.932 ± 25.040 | 578.227 ± 27.781 |

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261206_183317/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261206_183317/run.yaml`
- Timestamp: `2026-12-06T18:33:17.588474+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261206_183317`.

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

- `data/results/amd-cpu/cpu/einsum/20261206_183317/jax_cpu_t4_20261206_183317.log`
- `data/results/amd-cpu/cpu/einsum/20261206_183317/julia_omeinsum_t4_20261206_183317.log`
- `data/results/amd-cpu/cpu/einsum/20261206_183317/pytorch_cpu_t4_20261206_183317.log`
- `data/results/amd-cpu/cpu/einsum/20261206_183317/tenferro_eager_t4_20261206_183317.log`
- `data/results/amd-cpu/cpu/einsum/20261206_183317/tenferro_trace_t4_20261206_183317.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 2.447 ± 0.042 | **1.726 ± 0.016** | 2.313 ± 3.704 | 2.920 ± 0.559 | 12.474 ± 2.922 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.598 ± 0.018 | 0.457 ± 0.015 | **0.384 ± 0.017** | 0.798 ± 0.025 | 0.968 ± 1.310 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.433 ± 0.018 | 0.442 ± 0.016 | **0.215 ± 0.014** | 0.462 ± 0.040 | 3.845 ± 2.121 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.305 ± 0.016 | 0.442 ± 0.012 | **0.210 ± 0.024** | 0.452 ± 0.025 | 6.105 ± 4.196 |
| bin_elementwise_mul_2048x2048 | **0.882 ± 0.037** | 0.912 ± 0.026 | 5.780 ± 0.322 | 9.759 ± 0.220 | 18.922 ± 0.561 |
| bin_elementwise_mul_512x512 | **0.133 ± 0.017** | 0.148 ± 0.017 | 0.152 ± 0.018 | 0.394 ± 0.039 | 0.190 ± 0.766 |
| bin_matmul_1024 | 42.956 ± 0.738 | **22.897 ± 0.104** | 35.814 ± 0.208 | 36.009 ± 0.636 | 49.546 ± 7.956 |
| bin_matmul_256 | 0.631 ± 0.015 | **0.451 ± 0.021** | 0.854 ± 0.012 | 0.843 ± 0.066 | 0.965 ± 0.014 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.015 ± 0.001 | **0.010 ± 0.000** | 0.050 ± 0.005 | 0.203 ± 0.020 | 0.013 ± 0.002 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.049 ± 0.003 | **0.048 ± 0.004** | 0.219 ± 0.013 | 0.309 ± 0.020 | 0.056 ± 0.020 |
| bin_omeinsum_matmul_10x10 | 0.026 ± 0.002 | **0.014 ± 0.001** | 0.048 ± 0.007 | 0.188 ± 0.012 | 0.043 ± 0.003 |
| bin_outer_product_4096 | 22.434 ± 0.389 | 22.669 ± 0.676 | **18.820 ± 0.233** | 29.665 ± 0.390 | 308.625 ± 36.221 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 24.585 ± 0.504 | **23.780 ± 0.080** | 30.709 ± 0.475 | 39.597 ± 2.973 | 41.771 ± 6.915 |
| gm_queen5_5_3.wcsp | 3175.490 ± 72.699 | 3972.988 ± 86.318 | **2715.012 ± 36.215** | 5406.964 ± 57.532 | 8636.164 ± 128.834 |
| lm_batch_likelihood_brackets_4_4d | 17.446 ± 0.107 | 23.750 ± 0.262 | **17.027 ± 0.293** | 23.467 ± 1.412 | 44.074 ± 19.950 |
| lm_batch_likelihood_sentence_3_12d | **29.525 ± 0.398** | 55.276 ± 1.471 | 33.761 ± 0.971 | 55.729 ± 5.208 | 69.789 ± 14.567 |
| lm_batch_likelihood_sentence_4_4d | 19.199 ± 0.177 | 24.323 ± 0.384 | **17.855 ± 0.598** | 23.988 ± 1.216 | 40.916 ± 2.877 |
| nary_matmul_chain_64 | 0.067 ± 0.001 | **0.065 ± 0.001** | 0.095 ± 0.020 | 0.199 ± 0.022 | 0.151 ± 0.024 |
| str_matrix_chain_multiplication_100 | **7.077 ± 0.261** | 9.067 ± 0.172 | 10.903 ± 0.156 | 15.854 ± 0.659 | 14.604 ± 0.517 |
| str_mps_varying_inner_product_200 | **25.909 ± 0.574** | 29.163 ± 0.285 | 26.526 ± 0.551 | 31.068 ± 0.792 | 29.094 ± 9.250 |
| str_nw_mera_closed_120 | **689.221 ± 11.513** | 748.619 ± 10.142 | 962.298 ± 13.146 | 1183.557 ± 31.438 | 1236.265 ± 59.338 |
| str_nw_mera_open_26 | 625.374 ± 14.234 | 741.493 ± 16.929 | **593.455 ± 11.370** | 947.405 ± 23.295 | 1241.183 ± 77.079 |
| tensornetwork_permutation_focus_step409_316 | **184.293 ± 1.345** | 185.108 ± 1.539 | 349.217 ± 31.271 | 400.386 ± 10.249 | 540.018 ± 29.605 |
| tensornetwork_permutation_light_415 | 183.969 ± 1.912 | **154.748 ± 0.963** | 346.415 ± 13.287 | 414.766 ± 9.604 | 538.682 ± 21.828 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 2.447 ± 0.042 | **1.726 ± 0.016** | 2.313 ± 3.704 | 2.920 ± 0.559 | 12.474 ± 2.922 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.598 ± 0.018 | 0.457 ± 0.015 | **0.384 ± 0.017** | 0.798 ± 0.025 | 0.968 ± 1.310 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.433 ± 0.018 | 0.442 ± 0.016 | **0.215 ± 0.014** | 0.462 ± 0.040 | 3.845 ± 2.121 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.305 ± 0.016 | 0.442 ± 0.012 | **0.210 ± 0.024** | 0.452 ± 0.025 | 6.105 ± 4.196 |
| bin_elementwise_mul_2048x2048 | **0.882 ± 0.037** | 0.912 ± 0.026 | 5.780 ± 0.322 | 9.759 ± 0.220 | 18.922 ± 0.561 |
| bin_elementwise_mul_512x512 | **0.133 ± 0.017** | 0.148 ± 0.017 | 0.152 ± 0.018 | 0.394 ± 0.039 | 0.190 ± 0.766 |
| bin_matmul_1024 | 42.956 ± 0.738 | **22.897 ± 0.104** | 35.814 ± 0.208 | 36.009 ± 0.636 | 49.546 ± 7.956 |
| bin_matmul_256 | 0.631 ± 0.015 | **0.451 ± 0.021** | 0.854 ± 0.012 | 0.843 ± 0.066 | 0.965 ± 0.014 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.015 ± 0.001 | **0.010 ± 0.000** | 0.050 ± 0.005 | 0.203 ± 0.020 | 0.013 ± 0.002 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.049 ± 0.003 | **0.048 ± 0.004** | 0.219 ± 0.013 | 0.309 ± 0.020 | 0.056 ± 0.020 |
| bin_omeinsum_matmul_10x10 | 0.026 ± 0.002 | **0.014 ± 0.001** | 0.048 ± 0.007 | 0.188 ± 0.012 | 0.043 ± 0.003 |
| bin_outer_product_4096 | 22.434 ± 0.389 | 22.669 ± 0.676 | **18.820 ± 0.233** | 29.665 ± 0.390 | 308.625 ± 36.221 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 24.585 ± 0.504 | **23.780 ± 0.080** | 30.709 ± 0.475 | 39.597 ± 2.973 | 41.771 ± 6.915 |
| gm_queen5_5_3.wcsp | **1037.779 ± 21.006** | 1108.234 ± 8.894 | 1156.542 ± 31.354 | 1885.822 ± 34.056 | 3099.572 ± 44.887 |
| lm_batch_likelihood_brackets_4_4d | 18.316 ± 0.254 | 22.906 ± 0.259 | **18.059 ± 0.292** | 23.251 ± 1.818 | 46.404 ± 4.865 |
| lm_batch_likelihood_sentence_3_12d | **30.440 ± 0.236** | 69.012 ± 0.684 | 33.616 ± 0.423 | 66.312 ± 8.794 | 89.858 ± 47.400 |
| lm_batch_likelihood_sentence_4_4d | **17.568 ± 0.288** | 24.067 ± 0.346 | 18.661 ± 0.664 | 24.187 ± 1.805 | 47.638 ± 12.271 |
| nary_matmul_chain_64 | 0.067 ± 0.001 | **0.065 ± 0.001** | 0.095 ± 0.020 | 0.199 ± 0.022 | 0.151 ± 0.024 |
| str_matrix_chain_multiplication_100 | **8.458 ± 0.288** | 10.095 ± 0.466 | 10.996 ± 0.119 | 15.510 ± 1.626 | 14.590 ± 7.007 |
| str_mps_varying_inner_product_200 | **28.641 ± 0.485** | 32.036 ± 0.879 | 29.175 ± 0.481 | 32.182 ± 0.753 | 30.052 ± 7.578 |
| str_nw_mera_closed_120 | 731.777 ± 9.667 | **678.092 ± 19.248** | 768.251 ± 19.776 | 987.707 ± 38.282 | 921.789 ± 53.668 |
| str_nw_mera_open_26 | 636.750 ± 12.563 | 740.989 ± 17.361 | **600.358 ± 13.753** | 968.809 ± 24.054 | 1208.782 ± 101.904 |
| tensornetwork_permutation_focus_step409_316 | **184.293 ± 1.345** | 185.108 ± 1.539 | 349.217 ± 31.271 | 400.386 ± 10.249 | 540.018 ± 29.605 |
| tensornetwork_permutation_light_415 | 183.969 ± 1.912 | **154.748 ± 0.963** | 346.415 ± 13.287 | 414.766 ± 9.604 | 538.682 ± 21.828 |
