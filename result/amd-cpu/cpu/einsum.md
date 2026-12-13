# CPU Einsum Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`
- Benchmark commit: `bc8f4698f9340d07b411c27738e66c6c7e712cc3`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261213_175237/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261213_175237/run.yaml`
- Timestamp: `2026-12-13T17:52:37.923226+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261213_175237`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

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

- `data/results/amd-cpu/cpu/einsum/20261213_175237/jax_cpu_t1_20261213_175237.log`
- `data/results/amd-cpu/cpu/einsum/20261213_175237/julia_omeinsum_t1_20261213_175237.log`
- `data/results/amd-cpu/cpu/einsum/20261213_175237/pytorch_cpu_t1_20261213_175237.log`
- `data/results/amd-cpu/cpu/einsum/20261213_175237/tenferro_eager_t1_20261213_175237.log`
- `data/results/amd-cpu/cpu/einsum/20261213_175237/tenferro_trace_t1_20261213_175237.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 2.107 ± 0.072 | **1.477 ± 0.017** | 1.568 ± 0.158 | 4.381 ± 0.410 | 7.262 ± 4.108 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.342 ± 0.032 | **0.203 ± 0.004** | 0.238 ± 0.027 | 0.905 ± 0.098 | 0.748 ± 0.350 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 1.051 ± 0.092 | 1.125 ± 0.111 | **0.367 ± 0.023** | 0.551 ± 0.041 | 0.699 ± 3.147 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.936 ± 0.031 | 1.045 ± 0.048 | **0.351 ± 0.017** | 0.552 ± 0.026 | 3.334 ± 6.844 |
| bin_elementwise_mul_2048x2048 | **1.280 ± 0.045** | 1.353 ± 0.098 | 9.444 ± 0.239 | 19.855 ± 0.954 | 14.299 ± 4.018 |
| bin_elementwise_mul_512x512 | 0.214 ± 0.007 | **0.203 ± 0.018** | 0.243 ± 0.020 | 0.580 ± 0.036 | 0.460 ± 0.037 |
| bin_matmul_1024 | 25.383 ± 1.080 | 27.146 ± 1.267 | **21.867 ± 0.418** | 60.634 ± 2.298 | 41.815 ± 8.959 |
| bin_matmul_256 | 0.486 ± 0.070 | **0.358 ± 0.048** | 0.405 ± 0.016 | 1.074 ± 0.007 | 0.746 ± 0.029 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.009 ± 0.001 | **0.005 ± 0.000** | 0.020 ± 0.001 | 0.133 ± 0.018 | 0.012 ± 0.002 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.026 ± 0.001 | **0.025 ± 0.002** | 0.085 ± 0.003 | 0.184 ± 0.024 | 0.076 ± 0.022 |
| bin_omeinsum_matmul_10x10 | 0.013 ± 0.000 | **0.012 ± 0.000** | 0.017 ± 0.001 | 0.095 ± 0.013 | 0.017 ± 0.002 |
| bin_outer_product_4096 | 50.394 ± 5.666 | 53.296 ± 7.052 | **40.945 ± 3.363** | 55.733 ± 1.096 | 306.324 ± 69.553 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 24.644 ± 0.749 | **23.637 ± 0.754** | 31.724 ± 1.374 | 62.885 ± 1.520 | 41.826 ± 11.659 |
| gm_queen5_5_3.wcsp | 7838.789 ± 57.031 | **5448.396 ± 54.212** | 5468.178 ± 55.106 | 6107.361 ± 53.406 | 8853.336 ± 59.065 |
| lm_batch_likelihood_brackets_4_4d | 18.924 ± 0.437 | 27.863 ± 1.771 | 22.767 ± 1.053 | **16.283 ± 1.050** | 36.677 ± 24.719 |
| lm_batch_likelihood_sentence_3_12d | 30.958 ± 1.395 | 89.102 ± 29.254 | **25.572 ± 0.530** | 81.828 ± 13.145 | 76.881 ± 10.613 |
| lm_batch_likelihood_sentence_4_4d | 19.863 ± 0.223 | 28.394 ± 2.726 | 24.142 ± 0.873 | **19.142 ± 1.216** | 42.189 ± 14.153 |
| nary_matmul_chain_64 | 0.040 ± 0.015 | **0.022 ± 0.006** | 0.034 ± 0.014 | 0.151 ± 0.020 | 0.051 ± 0.010 |
| str_matrix_chain_multiplication_100 | 6.210 ± 0.260 | 6.871 ± 0.834 | **5.796 ± 0.223** | 12.833 ± 2.743 | 13.368 ± 1.627 |
| str_mps_varying_inner_product_200 | 9.027 ± 0.962 | 8.994 ± 0.133 | **7.726 ± 0.305** | 20.471 ± 2.563 | 22.737 ± 1.923 |
| str_nw_mera_closed_120 | **860.701 ± 11.709** | 927.831 ± 18.264 | 1288.718 ± 30.683 | 2384.727 ± 46.627 | 1534.774 ± 23.989 |
| str_nw_mera_open_26 | **712.125 ± 10.613** | 1155.933 ± 10.402 | 800.279 ± 8.023 | 2006.698 ± 47.668 | 1385.916 ± 30.739 |
| tensornetwork_permutation_focus_step409_316 | **223.576 ± 9.434** | 402.186 ± 4.223 | 555.574 ± 15.840 | 733.271 ± 28.927 | 541.957 ± 22.626 |
| tensornetwork_permutation_light_415 | **219.138 ± 14.969** | 293.368 ± 2.477 | 513.568 ± 12.816 | 764.280 ± 13.044 | 560.587 ± 31.875 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 2.107 ± 0.072 | **1.477 ± 0.017** | 1.568 ± 0.158 | 4.381 ± 0.410 | 7.262 ± 4.108 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.342 ± 0.032 | **0.203 ± 0.004** | 0.238 ± 0.027 | 0.905 ± 0.098 | 0.748 ± 0.350 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 1.051 ± 0.092 | 1.125 ± 0.111 | **0.367 ± 0.023** | 0.551 ± 0.041 | 0.699 ± 3.147 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.936 ± 0.031 | 1.045 ± 0.048 | **0.351 ± 0.017** | 0.552 ± 0.026 | 3.334 ± 6.844 |
| bin_elementwise_mul_2048x2048 | **1.280 ± 0.045** | 1.353 ± 0.098 | 9.444 ± 0.239 | 19.855 ± 0.954 | 14.299 ± 4.018 |
| bin_elementwise_mul_512x512 | 0.214 ± 0.007 | **0.203 ± 0.018** | 0.243 ± 0.020 | 0.580 ± 0.036 | 0.460 ± 0.037 |
| bin_matmul_1024 | 25.383 ± 1.080 | 27.146 ± 1.267 | **21.867 ± 0.418** | 60.634 ± 2.298 | 41.815 ± 8.959 |
| bin_matmul_256 | 0.486 ± 0.070 | **0.358 ± 0.048** | 0.405 ± 0.016 | 1.074 ± 0.007 | 0.746 ± 0.029 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.009 ± 0.001 | **0.005 ± 0.000** | 0.020 ± 0.001 | 0.133 ± 0.018 | 0.012 ± 0.002 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.026 ± 0.001 | **0.025 ± 0.002** | 0.085 ± 0.003 | 0.184 ± 0.024 | 0.076 ± 0.022 |
| bin_omeinsum_matmul_10x10 | 0.013 ± 0.000 | **0.012 ± 0.000** | 0.017 ± 0.001 | 0.095 ± 0.013 | 0.017 ± 0.002 |
| bin_outer_product_4096 | 50.394 ± 5.666 | 53.296 ± 7.052 | **40.945 ± 3.363** | 55.733 ± 1.096 | 306.324 ± 69.553 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 24.644 ± 0.749 | **23.637 ± 0.754** | 31.724 ± 1.374 | 62.885 ± 1.520 | 41.826 ± 11.659 |
| gm_queen5_5_3.wcsp | **2009.897 ± 26.832** | 2244.840 ± 26.097 | 2478.088 ± 21.239 | 2419.669 ± 44.901 | 3223.960 ± 32.876 |
| lm_batch_likelihood_brackets_4_4d | 19.826 ± 0.288 | 28.353 ± 1.552 | 21.295 ± 0.892 | **15.752 ± 1.682** | 34.676 ± 24.041 |
| lm_batch_likelihood_sentence_3_12d | 35.180 ± 1.435 | 116.817 ± 4.758 | **27.242 ± 1.013** | 77.652 ± 5.071 | 125.227 ± 71.380 |
| lm_batch_likelihood_sentence_4_4d | 17.891 ± 0.682 | 34.650 ± 3.058 | 21.945 ± 1.144 | **17.170 ± 1.773** | 35.194 ± 19.017 |
| nary_matmul_chain_64 | 0.040 ± 0.015 | **0.022 ± 0.006** | 0.034 ± 0.014 | 0.151 ± 0.020 | 0.051 ± 0.010 |
| str_matrix_chain_multiplication_100 | 7.124 ± 0.228 | 7.467 ± 0.512 | **5.841 ± 0.133** | 12.492 ± 0.529 | 13.071 ± 1.614 |
| str_mps_varying_inner_product_200 | 9.631 ± 0.355 | 9.985 ± 0.890 | **8.532 ± 0.743** | 20.434 ± 0.516 | 18.723 ± 5.141 |
| str_nw_mera_closed_120 | 802.037 ± 19.048 | **778.975 ± 17.282** | 949.578 ± 22.520 | 2058.526 ± 39.800 | 1185.647 ± 18.764 |
| str_nw_mera_open_26 | **737.274 ± 14.052** | 1170.207 ± 18.355 | 812.881 ± 18.221 | 2041.360 ± 49.346 | 1327.852 ± 87.421 |
| tensornetwork_permutation_focus_step409_316 | **223.576 ± 9.434** | 402.186 ± 4.223 | 555.574 ± 15.840 | 733.271 ± 28.927 | 541.957 ± 22.626 |
| tensornetwork_permutation_light_415 | **219.138 ± 14.969** | 293.368 ± 2.477 | 513.568 ± 12.816 | 764.280 ± 13.044 | 560.587 ± 31.875 |

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261213_182839/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261213_182839/run.yaml`
- Timestamp: `2026-12-13T18:28:39.050194+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261213_182839`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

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

- `data/results/amd-cpu/cpu/einsum/20261213_182839/jax_cpu_t4_20261213_182839.log`
- `data/results/amd-cpu/cpu/einsum/20261213_182839/julia_omeinsum_t4_20261213_182839.log`
- `data/results/amd-cpu/cpu/einsum/20261213_182839/pytorch_cpu_t4_20261213_182839.log`
- `data/results/amd-cpu/cpu/einsum/20261213_182839/tenferro_eager_t4_20261213_182839.log`
- `data/results/amd-cpu/cpu/einsum/20261213_182839/tenferro_trace_t4_20261213_182839.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.786 ± 0.078 | 1.450 ± 0.034 | **0.891 ± 0.309** | 2.992 ± 0.544 | 9.612 ± 3.852 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.462 ± 0.024 | 0.353 ± 0.025 | **0.142 ± 0.023** | 0.828 ± 0.065 | 0.828 ± 0.862 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.370 ± 0.015 | 0.360 ± 0.012 | **0.208 ± 0.017** | 0.454 ± 0.126 | 1.461 ± 2.857 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.294 ± 0.011 | 0.409 ± 0.037 | **0.202 ± 0.019** | 0.425 ± 0.057 | 5.972 ± 6.204 |
| bin_elementwise_mul_2048x2048 | 0.609 ± 0.031 | **0.602 ± 0.010** | 5.340 ± 0.566 | 10.821 ± 0.515 | 14.621 ± 5.342 |
| bin_elementwise_mul_512x512 | **0.120 ± 0.006** | 0.129 ± 0.017 | 0.153 ± 0.018 | 0.432 ± 0.028 | 0.327 ± 0.387 |
| bin_matmul_1024 | 15.296 ± 0.902 | 14.409 ± 0.855 | **11.421 ± 1.291** | 32.542 ± 2.323 | 32.036 ± 9.467 |
| bin_matmul_256 | 0.304 ± 0.022 | 0.240 ± 0.024 | **0.225 ± 0.021** | 0.759 ± 0.086 | 0.715 ± 0.083 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.010 ± 0.000 | **0.008 ± 0.000** | 0.026 ± 0.001 | 0.128 ± 0.022 | 0.010 ± 0.002 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.033 ± 0.002 | **0.032 ± 0.001** | 0.124 ± 0.006 | 0.197 ± 0.025 | 0.042 ± 0.011 |
| bin_omeinsum_matmul_10x10 | 0.020 ± 0.001 | **0.015 ± 0.000** | 0.022 ± 0.003 | 0.091 ± 0.009 | 0.019 ± 0.002 |
| bin_outer_product_4096 | 21.027 ± 1.426 | 21.411 ± 0.303 | **18.974 ± 0.621** | 30.640 ± 0.999 | 336.650 ± 66.697 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 13.448 ± 0.985 | **13.187 ± 1.305** | 15.845 ± 1.386 | 34.239 ± 2.233 | 27.947 ± 13.084 |
| gm_queen5_5_3.wcsp | 3671.940 ± 48.506 | 3812.339 ± 45.782 | **2290.897 ± 34.601** | 3943.624 ± 43.143 | 8192.773 ± 111.777 |
| lm_batch_likelihood_brackets_4_4d | **10.817 ± 0.509** | 16.865 ± 1.323 | 11.174 ± 0.709 | 21.899 ± 2.203 | 33.080 ± 24.782 |
| lm_batch_likelihood_sentence_3_12d | 16.600 ± 0.792 | 66.869 ± 12.831 | **13.825 ± 0.927** | 61.242 ± 9.128 | 72.887 ± 11.573 |
| lm_batch_likelihood_sentence_4_4d | 12.180 ± 0.610 | 16.906 ± 0.893 | **11.203 ± 0.825** | 23.472 ± 1.440 | 36.882 ± 9.974 |
| nary_matmul_chain_64 | 0.042 ± 0.009 | 0.045 ± 0.009 | **0.038 ± 0.001** | 0.168 ± 0.009 | 0.061 ± 0.011 |
| str_matrix_chain_multiplication_100 | 4.904 ± 0.533 | 5.470 ± 0.222 | **4.396 ± 0.308** | 13.076 ± 1.628 | 12.730 ± 9.749 |
| str_mps_varying_inner_product_200 | 10.344 ± 0.675 | 11.048 ± 0.528 | **9.049 ± 0.169** | 26.326 ± 2.296 | 23.164 ± 4.562 |
| str_nw_mera_closed_120 | **470.608 ± 13.304** | 532.348 ± 12.914 | 660.906 ± 22.440 | 1083.942 ± 25.461 | 1067.496 ± 85.157 |
| str_nw_mera_open_26 | 442.447 ± 17.934 | 583.636 ± 5.592 | **396.215 ± 12.023** | 920.055 ± 21.669 | 1103.247 ± 79.764 |
| tensornetwork_permutation_focus_step409_316 | **139.957 ± 3.318** | 210.703 ± 4.270 | 245.409 ± 9.498 | 418.286 ± 19.044 | 513.997 ± 40.043 |
| tensornetwork_permutation_light_415 | 161.037 ± 4.840 | **129.683 ± 5.257** | 236.198 ± 4.918 | 422.992 ± 15.320 | 503.769 ± 43.299 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.786 ± 0.078 | 1.450 ± 0.034 | **0.891 ± 0.309** | 2.992 ± 0.544 | 9.612 ± 3.852 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.462 ± 0.024 | 0.353 ± 0.025 | **0.142 ± 0.023** | 0.828 ± 0.065 | 0.828 ± 0.862 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.370 ± 0.015 | 0.360 ± 0.012 | **0.208 ± 0.017** | 0.454 ± 0.126 | 1.461 ± 2.857 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.294 ± 0.011 | 0.409 ± 0.037 | **0.202 ± 0.019** | 0.425 ± 0.057 | 5.972 ± 6.204 |
| bin_elementwise_mul_2048x2048 | 0.609 ± 0.031 | **0.602 ± 0.010** | 5.340 ± 0.566 | 10.821 ± 0.515 | 14.621 ± 5.342 |
| bin_elementwise_mul_512x512 | **0.120 ± 0.006** | 0.129 ± 0.017 | 0.153 ± 0.018 | 0.432 ± 0.028 | 0.327 ± 0.387 |
| bin_matmul_1024 | 15.296 ± 0.902 | 14.409 ± 0.855 | **11.421 ± 1.291** | 32.542 ± 2.323 | 32.036 ± 9.467 |
| bin_matmul_256 | 0.304 ± 0.022 | 0.240 ± 0.024 | **0.225 ± 0.021** | 0.759 ± 0.086 | 0.715 ± 0.083 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.010 ± 0.000 | **0.008 ± 0.000** | 0.026 ± 0.001 | 0.128 ± 0.022 | 0.010 ± 0.002 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.033 ± 0.002 | **0.032 ± 0.001** | 0.124 ± 0.006 | 0.197 ± 0.025 | 0.042 ± 0.011 |
| bin_omeinsum_matmul_10x10 | 0.020 ± 0.001 | **0.015 ± 0.000** | 0.022 ± 0.003 | 0.091 ± 0.009 | 0.019 ± 0.002 |
| bin_outer_product_4096 | 21.027 ± 1.426 | 21.411 ± 0.303 | **18.974 ± 0.621** | 30.640 ± 0.999 | 336.650 ± 66.697 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 13.448 ± 0.985 | **13.187 ± 1.305** | 15.845 ± 1.386 | 34.239 ± 2.233 | 27.947 ± 13.084 |
| gm_queen5_5_3.wcsp | **889.105 ± 12.184** | 993.841 ± 20.260 | 974.720 ± 11.011 | 1574.562 ± 43.291 | 3115.160 ± 98.028 |
| lm_batch_likelihood_brackets_4_4d | 12.461 ± 0.383 | 17.656 ± 0.939 | **11.060 ± 0.548** | 21.875 ± 1.694 | 33.683 ± 3.546 |
| lm_batch_likelihood_sentence_3_12d | 18.740 ± 1.521 | 76.674 ± 6.394 | **14.528 ± 1.016** | 60.635 ± 9.705 | 81.381 ± 71.289 |
| lm_batch_likelihood_sentence_4_4d | **11.511 ± 0.350** | 21.178 ± 1.830 | 11.545 ± 0.810 | 22.463 ± 1.753 | 38.198 ± 3.311 |
| nary_matmul_chain_64 | 0.042 ± 0.009 | 0.045 ± 0.009 | **0.038 ± 0.001** | 0.168 ± 0.009 | 0.061 ± 0.011 |
| str_matrix_chain_multiplication_100 | 5.248 ± 0.362 | 5.776 ± 0.217 | **4.830 ± 0.371** | 13.696 ± 2.180 | 11.604 ± 1.602 |
| str_mps_varying_inner_product_200 | 12.574 ± 0.446 | 14.758 ± 1.191 | **11.301 ± 0.428** | 26.749 ± 3.345 | 18.650 ± 5.066 |
| str_nw_mera_closed_120 | 485.127 ± 12.590 | **472.147 ± 13.214** | 507.915 ± 23.125 | 930.764 ± 16.953 | 813.513 ± 58.564 |
| str_nw_mera_open_26 | 441.188 ± 5.235 | 588.956 ± 10.216 | **400.021 ± 16.541** | 943.976 ± 25.263 | 1072.213 ± 47.938 |
| tensornetwork_permutation_focus_step409_316 | **139.957 ± 3.318** | 210.703 ± 4.270 | 245.409 ± 9.498 | 418.286 ± 19.044 | 513.997 ± 40.043 |
| tensornetwork_permutation_light_415 | 161.037 ± 4.840 | **129.683 ± 5.257** | 236.198 ± 4.918 | 422.992 ± 15.320 | 503.769 ± 43.299 |
