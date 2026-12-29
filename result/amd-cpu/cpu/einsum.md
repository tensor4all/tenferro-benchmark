# CPU Einsum Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`
- Benchmark commit: `47a648279caf9c738c193844efb8768bdf691d92`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261229_175244/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261229_175244/run.yaml`
- Timestamp: `2026-12-29T17:52:44.338818+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261229_175244`.

- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`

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

- Julia: version `1.13.6`, OMEinsum.jl `0.9.4`, BLAS provider `LBTConfig([ILP64] libopenblas64_.so)`, probe threads `1`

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

- `data/results/amd-cpu/cpu/einsum/20261229_175244/jax_cpu_t1_20261229_175244.log`
- `data/results/amd-cpu/cpu/einsum/20261229_175244/julia_omeinsum_t1_20261229_175244.log`
- `data/results/amd-cpu/cpu/einsum/20261229_175244/pytorch_cpu_t1_20261229_175244.log`
- `data/results/amd-cpu/cpu/einsum/20261229_175244/tenferro_eager_t1_20261229_175244.log`
- `data/results/amd-cpu/cpu/einsum/20261229_175244/tenferro_trace_t1_20261229_175244.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 2.927 ± 0.023 | **2.903 ± 0.008** | 4.090 ± 0.020 | 4.715 ± 0.180 | 8.847 ± 3.160 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.407 ± 0.013 | **0.400 ± 0.009** | 0.655 ± 0.019 | 0.840 ± 0.029 | 0.923 ± 1.108 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.741 ± 0.004 | 0.739 ± 0.018 | **0.205 ± 0.008** | 0.626 ± 0.033 | 3.821 ± 3.233 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.990 ± 0.008 | 0.750 ± 0.008 | **0.207 ± 0.014** | 0.739 ± 0.110 | 3.125 ± 6.478 |
| bin_elementwise_mul_2048x2048 | 1.940 ± 0.143 | **1.737 ± 0.129** | 16.740 ± 0.268 | 18.620 ± 0.664 | 19.558 ± 5.430 |
| bin_elementwise_mul_512x512 | 0.138 ± 0.003 | **0.121 ± 0.001** | 0.148 ± 0.010 | 0.391 ± 0.019 | 0.145 ± 0.040 |
| bin_matmul_1024 | 48.053 ± 0.313 | **47.813 ± 0.204** | 59.972 ± 0.272 | 63.996 ± 0.587 | 71.012 ± 8.672 |
| bin_matmul_256 | **0.757 ± 0.005** | **0.757 ± 0.006** | 1.350 ± 0.017 | 1.172 ± 0.015 | 1.247 ± 0.162 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.012 ± 0.000 | **0.005 ± 0.000** | 0.037 ± 0.018 | 0.195 ± 0.017 | 0.014 ± 0.002 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.037 ± 0.003 | **0.027 ± 0.001** | 0.146 ± 0.005 | 0.235 ± 0.033 | 0.052 ± 0.002 |
| bin_omeinsum_matmul_10x10 | 0.015 ± 0.001 | **0.010 ± 0.001** | 0.035 ± 0.003 | 0.150 ± 0.017 | 0.027 ± 0.002 |
| bin_outer_product_4096 | 65.554 ± 0.465 | 66.782 ± 0.798 | **54.898 ± 0.820** | 57.620 ± 1.327 | 320.010 ± 7.514 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 50.075 ± 0.125 | **49.563 ± 0.055** | 60.684 ± 0.290 | 66.164 ± 3.269 | 67.459 ± 13.624 |
| gm_queen5_5_3.wcsp | 6512.169 ± 69.505 | **5966.277 ± 81.022** | 6362.030 ± 55.922 | 8157.235 ± 77.572 | 9442.181 ± 189.694 |
| lm_batch_likelihood_brackets_4_4d | 25.246 ± 0.223 | 33.390 ± 0.348 | 35.609 ± 0.977 | **14.721 ± 0.497** | 33.930 ± 13.737 |
| lm_batch_likelihood_sentence_3_12d | **53.741 ± 1.058** | 85.845 ± 6.669 | 108.108 ± 1.915 | 98.538 ± 2.852 | 79.717 ± 10.329 |
| lm_batch_likelihood_sentence_4_4d | 28.778 ± 0.457 | 35.537 ± 0.265 | 37.528 ± 1.723 | **17.042 ± 0.437** | 41.977 ± 10.595 |
| nary_matmul_chain_64 | **0.043 ± 0.006** | 0.045 ± 0.016 | 0.081 ± 0.008 | 0.200 ± 0.020 | 0.080 ± 0.010 |
| str_matrix_chain_multiplication_100 | **11.261 ± 0.156** | 12.260 ± 0.181 | 16.264 ± 0.307 | 15.394 ± 0.408 | 16.920 ± 4.584 |
| str_mps_varying_inner_product_200 | **15.559 ± 0.487** | 15.790 ± 0.546 | 26.085 ± 0.539 | 23.895 ± 0.894 | 26.021 ± 1.111 |
| str_nw_mera_closed_120 | **1345.305 ± 3.164** | 1405.058 ± 18.458 | 2028.887 ± 23.472 | 2518.191 ± 23.189 | 1880.020 ± 38.125 |
| str_nw_mera_open_26 | **1091.179 ± 12.187** | 1518.832 ± 34.573 | 1254.036 ± 6.055 | 1993.609 ± 13.823 | 1652.389 ± 22.338 |
| tensornetwork_permutation_focus_step409_316 | **307.047 ± 5.878** | 460.354 ± 5.248 | 923.765 ± 5.554 | 694.416 ± 24.241 | 611.337 ± 44.856 |
| tensornetwork_permutation_light_415 | **308.850 ± 8.692** | 375.513 ± 3.427 | 881.103 ± 7.157 | 720.747 ± 32.514 | 594.985 ± 15.114 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 2.927 ± 0.023 | **2.903 ± 0.008** | 4.090 ± 0.020 | 4.715 ± 0.180 | 8.847 ± 3.160 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.407 ± 0.013 | **0.400 ± 0.009** | 0.655 ± 0.019 | 0.840 ± 0.029 | 0.923 ± 1.108 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.741 ± 0.004 | 0.739 ± 0.018 | **0.205 ± 0.008** | 0.626 ± 0.033 | 3.821 ± 3.233 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.990 ± 0.008 | 0.750 ± 0.008 | **0.207 ± 0.014** | 0.739 ± 0.110 | 3.125 ± 6.478 |
| bin_elementwise_mul_2048x2048 | 1.940 ± 0.143 | **1.737 ± 0.129** | 16.740 ± 0.268 | 18.620 ± 0.664 | 19.558 ± 5.430 |
| bin_elementwise_mul_512x512 | 0.138 ± 0.003 | **0.121 ± 0.001** | 0.148 ± 0.010 | 0.391 ± 0.019 | 0.145 ± 0.040 |
| bin_matmul_1024 | 48.053 ± 0.313 | **47.813 ± 0.204** | 59.972 ± 0.272 | 63.996 ± 0.587 | 71.012 ± 8.672 |
| bin_matmul_256 | **0.757 ± 0.005** | **0.757 ± 0.006** | 1.350 ± 0.017 | 1.172 ± 0.015 | 1.247 ± 0.162 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.012 ± 0.000 | **0.005 ± 0.000** | 0.037 ± 0.018 | 0.195 ± 0.017 | 0.014 ± 0.002 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.037 ± 0.003 | **0.027 ± 0.001** | 0.146 ± 0.005 | 0.235 ± 0.033 | 0.052 ± 0.002 |
| bin_omeinsum_matmul_10x10 | 0.015 ± 0.001 | **0.010 ± 0.001** | 0.035 ± 0.003 | 0.150 ± 0.017 | 0.027 ± 0.002 |
| bin_outer_product_4096 | 65.554 ± 0.465 | 66.782 ± 0.798 | **54.898 ± 0.820** | 57.620 ± 1.327 | 320.010 ± 7.514 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 50.075 ± 0.125 | **49.563 ± 0.055** | 60.684 ± 0.290 | 66.164 ± 3.269 | 67.459 ± 13.624 |
| gm_queen5_5_3.wcsp | 2294.952 ± 37.630 | **2278.846 ± 32.137** | 2469.498 ± 61.096 | 2785.972 ± 20.755 | 3450.921 ± 75.801 |
| lm_batch_likelihood_brackets_4_4d | 27.875 ± 0.128 | 30.970 ± 0.289 | 36.195 ± 1.510 | **15.123 ± 0.393** | 43.636 ± 40.003 |
| lm_batch_likelihood_sentence_3_12d | **56.092 ± 0.306** | 92.369 ± 1.439 | 67.349 ± 0.258 | 73.529 ± 1.866 | 109.951 ± 46.179 |
| lm_batch_likelihood_sentence_4_4d | 26.042 ± 0.183 | 35.472 ± 0.490 | 38.785 ± 0.281 | **16.096 ± 0.738** | 37.775 ± 37.746 |
| nary_matmul_chain_64 | **0.043 ± 0.006** | 0.045 ± 0.016 | 0.081 ± 0.008 | 0.200 ± 0.020 | 0.080 ± 0.010 |
| str_matrix_chain_multiplication_100 | **11.112 ± 0.269** | 13.369 ± 0.238 | 16.023 ± 0.301 | 14.860 ± 0.253 | 17.876 ± 0.702 |
| str_mps_varying_inner_product_200 | **14.581 ± 0.095** | 15.428 ± 0.126 | 25.511 ± 0.218 | 23.401 ± 0.613 | 26.626 ± 9.676 |
| str_nw_mera_closed_120 | 1337.251 ± 4.333 | **1294.640 ± 20.484** | 1541.810 ± 14.673 | 2100.750 ± 56.198 | 1543.129 ± 47.238 |
| str_nw_mera_open_26 | **1090.940 ± 8.477** | 1545.678 ± 10.678 | 1246.818 ± 8.946 | 2020.149 ± 18.430 | 1656.824 ± 27.247 |
| tensornetwork_permutation_focus_step409_316 | **307.047 ± 5.878** | 460.354 ± 5.248 | 923.765 ± 5.554 | 694.416 ± 24.241 | 611.337 ± 44.856 |
| tensornetwork_permutation_light_415 | **308.850 ± 8.692** | 375.513 ± 3.427 | 881.103 ± 7.157 | 720.747 ± 32.514 | 594.985 ± 15.114 |

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261229_183658/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261229_183658/run.yaml`
- Timestamp: `2026-12-29T18:36:58.134532+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261229_183658`.

- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`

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

- Julia: version `1.13.6`, OMEinsum.jl `0.9.4`, BLAS provider `LBTConfig([ILP64] libopenblas64_.so)`, probe threads `4`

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

- `data/results/amd-cpu/cpu/einsum/20261229_183658/jax_cpu_t4_20261229_183658.log`
- `data/results/amd-cpu/cpu/einsum/20261229_183658/julia_omeinsum_t4_20261229_183658.log`
- `data/results/amd-cpu/cpu/einsum/20261229_183658/pytorch_cpu_t4_20261229_183658.log`
- `data/results/amd-cpu/cpu/einsum/20261229_183658/tenferro_eager_t4_20261229_183658.log`
- `data/results/amd-cpu/cpu/einsum/20261229_183658/tenferro_trace_t4_20261229_183658.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.581 ± 0.055 | **1.566 ± 0.016** | 2.287 ± 2.954 | 2.832 ± 0.549 | 8.936 ± 8.877 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.470 ± 0.013 | 0.459 ± 0.020 | **0.379 ± 0.012** | 0.835 ± 0.009 | 0.909 ± 0.395 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.325 ± 0.016 | 0.316 ± 0.015 | **0.206 ± 0.013** | 0.485 ± 0.036 | 3.889 ± 3.375 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.300 ± 0.012 | 0.320 ± 0.013 | **0.207 ± 0.012** | 0.517 ± 0.039 | 3.471 ± 3.880 |
| bin_elementwise_mul_2048x2048 | 0.976 ± 0.116 | **0.849 ± 0.030** | 6.093 ± 0.188 | 9.837 ± 0.282 | 19.465 ± 0.503 |
| bin_elementwise_mul_512x512 | 0.159 ± 0.026 | **0.149 ± 0.023** | 0.154 ± 0.007 | 0.376 ± 0.031 | 0.163 ± 0.792 |
| bin_matmul_1024 | 22.981 ± 0.147 | **22.967 ± 0.104** | 35.819 ± 0.279 | 36.012 ± 0.812 | 52.511 ± 14.154 |
| bin_matmul_256 | 0.397 ± 0.013 | **0.387 ± 0.013** | 0.856 ± 0.008 | 0.869 ± 0.041 | 0.954 ± 0.055 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.019 ± 0.001 | **0.008 ± 0.000** | 0.052 ± 0.012 | 0.194 ± 0.021 | 0.013 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.056 ± 0.003 | **0.039 ± 0.003** | 0.224 ± 0.013 | 0.260 ± 0.024 | 0.053 ± 0.002 |
| bin_omeinsum_matmul_10x10 | 0.024 ± 0.001 | **0.010 ± 0.000** | 0.049 ± 0.005 | 0.149 ± 0.025 | 0.027 ± 0.001 |
| bin_outer_product_4096 | 22.899 ± 0.484 | 23.217 ± 0.616 | **19.266 ± 0.310** | 29.313 ± 0.228 | 299.768 ± 31.627 |
| bin_permuted_r4_abcd_dbef_acef_d32 | **24.652 ± 0.159** | 24.880 ± 0.146 | 30.354 ± 0.232 | 39.023 ± 1.310 | 43.454 ± 8.460 |
| gm_queen5_5_3.wcsp | 3285.170 ± 34.167 | 4120.077 ± 101.025 | **2725.357 ± 30.237** | 5501.143 ± 102.394 | 8958.356 ± 223.374 |
| lm_batch_likelihood_brackets_4_4d | 18.051 ± 0.172 | 23.008 ± 0.254 | **17.018 ± 0.564** | 22.918 ± 1.425 | 52.442 ± 16.775 |
| lm_batch_likelihood_sentence_3_12d | **28.629 ± 0.232** | 48.066 ± 2.040 | 32.957 ± 0.246 | 56.066 ± 6.812 | 75.874 ± 15.503 |
| lm_batch_likelihood_sentence_4_4d | 19.687 ± 0.135 | 23.843 ± 0.466 | **18.018 ± 0.308** | 23.663 ± 1.251 | 51.138 ± 22.662 |
| nary_matmul_chain_64 | 0.069 ± 0.001 | **0.063 ± 0.000** | 0.092 ± 0.011 | 0.200 ± 0.030 | 0.153 ± 0.047 |
| str_matrix_chain_multiplication_100 | **6.857 ± 0.236** | 7.561 ± 0.292 | 11.118 ± 0.290 | 15.990 ± 1.549 | 15.141 ± 0.444 |
| str_mps_varying_inner_product_200 | **25.983 ± 0.679** | 28.904 ± 0.488 | 26.124 ± 0.397 | 31.374 ± 1.115 | 34.749 ± 4.272 |
| str_nw_mera_closed_120 | **694.691 ± 11.896** | 754.265 ± 10.269 | 970.892 ± 13.147 | 1189.564 ± 20.659 | 1247.333 ± 73.218 |
| str_nw_mera_open_26 | 630.336 ± 15.840 | 746.676 ± 16.991 | **600.396 ± 9.563** | 962.413 ± 19.534 | 1278.696 ± 52.297 |
| tensornetwork_permutation_focus_step409_316 | **188.240 ± 2.593** | 220.063 ± 2.024 | 348.264 ± 7.893 | 417.306 ± 19.791 | 593.564 ± 44.973 |
| tensornetwork_permutation_light_415 | 231.945 ± 53.571 | **169.226 ± 1.171** | 347.338 ± 2.655 | 432.808 ± 13.473 | 579.645 ± 17.730 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.581 ± 0.055 | **1.566 ± 0.016** | 2.287 ± 2.954 | 2.832 ± 0.549 | 8.936 ± 8.877 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.470 ± 0.013 | 0.459 ± 0.020 | **0.379 ± 0.012** | 0.835 ± 0.009 | 0.909 ± 0.395 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.325 ± 0.016 | 0.316 ± 0.015 | **0.206 ± 0.013** | 0.485 ± 0.036 | 3.889 ± 3.375 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.300 ± 0.012 | 0.320 ± 0.013 | **0.207 ± 0.012** | 0.517 ± 0.039 | 3.471 ± 3.880 |
| bin_elementwise_mul_2048x2048 | 0.976 ± 0.116 | **0.849 ± 0.030** | 6.093 ± 0.188 | 9.837 ± 0.282 | 19.465 ± 0.503 |
| bin_elementwise_mul_512x512 | 0.159 ± 0.026 | **0.149 ± 0.023** | 0.154 ± 0.007 | 0.376 ± 0.031 | 0.163 ± 0.792 |
| bin_matmul_1024 | 22.981 ± 0.147 | **22.967 ± 0.104** | 35.819 ± 0.279 | 36.012 ± 0.812 | 52.511 ± 14.154 |
| bin_matmul_256 | 0.397 ± 0.013 | **0.387 ± 0.013** | 0.856 ± 0.008 | 0.869 ± 0.041 | 0.954 ± 0.055 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.019 ± 0.001 | **0.008 ± 0.000** | 0.052 ± 0.012 | 0.194 ± 0.021 | 0.013 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.056 ± 0.003 | **0.039 ± 0.003** | 0.224 ± 0.013 | 0.260 ± 0.024 | 0.053 ± 0.002 |
| bin_omeinsum_matmul_10x10 | 0.024 ± 0.001 | **0.010 ± 0.000** | 0.049 ± 0.005 | 0.149 ± 0.025 | 0.027 ± 0.001 |
| bin_outer_product_4096 | 22.899 ± 0.484 | 23.217 ± 0.616 | **19.266 ± 0.310** | 29.313 ± 0.228 | 299.768 ± 31.627 |
| bin_permuted_r4_abcd_dbef_acef_d32 | **24.652 ± 0.159** | 24.880 ± 0.146 | 30.354 ± 0.232 | 39.023 ± 1.310 | 43.454 ± 8.460 |
| gm_queen5_5_3.wcsp | **1031.363 ± 3.069** | 1126.598 ± 19.236 | 1159.333 ± 13.754 | 1908.640 ± 39.449 | 3216.204 ± 43.680 |
| lm_batch_likelihood_brackets_4_4d | 18.225 ± 0.120 | 21.282 ± 0.190 | **17.727 ± 0.419** | 24.362 ± 1.453 | 46.754 ± 1.691 |
| lm_batch_likelihood_sentence_3_12d | **29.310 ± 0.156** | 50.191 ± 0.578 | 60.128 ± 1.079 | 64.554 ± 12.032 | 105.352 ± 45.412 |
| lm_batch_likelihood_sentence_4_4d | **16.893 ± 0.129** | 22.507 ± 0.775 | 18.054 ± 0.155 | 24.346 ± 0.974 | 51.676 ± 12.691 |
| nary_matmul_chain_64 | 0.069 ± 0.001 | **0.063 ± 0.000** | 0.092 ± 0.011 | 0.200 ± 0.030 | 0.153 ± 0.047 |
| str_matrix_chain_multiplication_100 | **7.548 ± 0.091** | 8.007 ± 0.180 | 11.000 ± 0.157 | 16.789 ± 3.712 | 14.747 ± 0.600 |
| str_mps_varying_inner_product_200 | 29.022 ± 0.402 | 31.774 ± 0.420 | 29.366 ± 0.604 | 32.262 ± 1.029 | **24.777 ± 7.484** |
| str_nw_mera_closed_120 | 738.178 ± 12.336 | **675.144 ± 15.624** | 771.847 ± 21.560 | 989.040 ± 13.244 | 962.413 ± 73.222 |
| str_nw_mera_open_26 | 635.202 ± 11.785 | 770.417 ± 6.287 | **610.154 ± 14.546** | 983.912 ± 46.830 | 1221.876 ± 73.599 |
| tensornetwork_permutation_focus_step409_316 | **188.240 ± 2.593** | 220.063 ± 2.024 | 348.264 ± 7.893 | 417.306 ± 19.791 | 593.564 ± 44.973 |
| tensornetwork_permutation_light_415 | 231.945 ± 53.571 | **169.226 ± 1.171** | 347.338 ± 2.655 | 432.808 ± 13.473 | 579.645 ± 17.730 |
