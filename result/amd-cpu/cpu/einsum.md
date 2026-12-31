# CPU Einsum Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`
- Benchmark commit: `e66381fb70bb385b0b916c95aceb46bbabb9759f`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261231_175207/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261231_175207/run.yaml`
- Timestamp: `2026-12-31T17:52:07.405492+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261231_175207`.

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

- `data/results/amd-cpu/cpu/einsum/20261231_175207/jax_cpu_t1_20261231_175207.log`
- `data/results/amd-cpu/cpu/einsum/20261231_175207/julia_omeinsum_t1_20261231_175207.log`
- `data/results/amd-cpu/cpu/einsum/20261231_175207/pytorch_cpu_t1_20261231_175207.log`
- `data/results/amd-cpu/cpu/einsum/20261231_175207/tenferro_eager_t1_20261231_175207.log`
- `data/results/amd-cpu/cpu/einsum/20261231_175207/tenferro_trace_t1_20261231_175207.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 2.929 ± 0.024 | **2.910 ± 0.006** | 4.114 ± 0.069 | 4.816 ± 0.160 | 9.826 ± 4.943 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.415 ± 0.014 | **0.404 ± 0.016** | 0.656 ± 0.014 | 0.840 ± 0.053 | 0.989 ± 1.497 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.742 ± 0.005 | 0.742 ± 0.012 | **0.223 ± 0.030** | 0.575 ± 0.052 | 3.882 ± 2.083 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.985 ± 0.011 | 0.742 ± 0.008 | **0.200 ± 0.016** | 0.590 ± 0.042 | 5.662 ± 6.553 |
| bin_elementwise_mul_2048x2048 | 2.075 ± 0.105 | **1.847 ± 0.081** | 16.862 ± 0.606 | 18.628 ± 0.531 | 19.760 ± 4.344 |
| bin_elementwise_mul_512x512 | 0.126 ± 0.002 | **0.121 ± 0.010** | 0.144 ± 0.008 | 0.364 ± 0.044 | 0.167 ± 0.793 |
| bin_matmul_1024 | **48.429 ± 0.984** | 48.593 ± 0.661 | 60.514 ± 0.621 | 64.490 ± 0.400 | 70.000 ± 7.530 |
| bin_matmul_256 | 0.760 ± 0.019 | **0.716 ± 0.017** | 1.350 ± 0.017 | 1.173 ± 0.054 | 1.281 ± 0.872 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.012 ± 0.000 | **0.005 ± 0.000** | 0.037 ± 0.005 | 0.201 ± 0.025 | 0.013 ± 0.002 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.042 ± 0.001 | **0.026 ± 0.001** | 0.147 ± 0.010 | 0.227 ± 0.021 | 0.053 ± 0.003 |
| bin_omeinsum_matmul_10x10 | 0.015 ± 0.001 | **0.006 ± 0.007** | 0.034 ± 0.002 | 0.154 ± 0.037 | 0.027 ± 0.001 |
| bin_outer_product_4096 | 65.683 ± 0.781 | 64.364 ± 1.083 | **54.952 ± 0.625** | 57.790 ± 1.542 | 319.001 ± 43.957 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 50.869 ± 0.680 | **49.889 ± 0.457** | 63.736 ± 0.591 | 66.987 ± 3.698 | 64.242 ± 11.959 |
| gm_queen5_5_3.wcsp | 6566.198 ± 86.486 | **5873.271 ± 62.253** | 6352.611 ± 38.345 | 8343.083 ± 114.898 | 9356.218 ± 114.387 |
| lm_batch_likelihood_brackets_4_4d | 26.164 ± 0.666 | 33.248 ± 0.908 | 35.618 ± 0.611 | **16.786 ± 0.498** | 37.868 ± 20.007 |
| lm_batch_likelihood_sentence_3_12d | **55.076 ± 1.520** | 80.645 ± 6.752 | 110.592 ± 1.912 | 98.681 ± 4.597 | 80.877 ± 21.885 |
| lm_batch_likelihood_sentence_4_4d | 29.487 ± 0.983 | 36.044 ± 1.208 | 38.900 ± 0.681 | **17.244 ± 0.477** | 35.463 ± 5.468 |
| nary_matmul_chain_64 | **0.042 ± 0.001** | 0.047 ± 0.017 | 0.080 ± 0.009 | 0.200 ± 0.032 | 0.074 ± 0.014 |
| str_matrix_chain_multiplication_100 | **12.125 ± 0.273** | 14.289 ± 0.234 | 16.424 ± 0.231 | 15.430 ± 0.642 | 16.936 ± 0.334 |
| str_mps_varying_inner_product_200 | **15.428 ± 0.141** | 16.146 ± 0.163 | 26.625 ± 0.437 | 24.100 ± 0.451 | 26.058 ± 7.740 |
| str_nw_mera_closed_120 | **1354.050 ± 11.905** | 1434.977 ± 6.529 | 2009.847 ± 15.672 | 2525.955 ± 22.173 | 1899.637 ± 31.603 |
| str_nw_mera_open_26 | **1097.779 ± 6.581** | 1502.138 ± 20.201 | 1275.851 ± 8.172 | 2002.004 ± 16.472 | 1677.798 ± 37.493 |
| tensornetwork_permutation_focus_step409_316 | **302.507 ± 3.553** | 454.272 ± 28.241 | 928.171 ± 3.176 | 1045.818 ± 114.394 | 614.518 ± 31.714 |
| tensornetwork_permutation_light_415 | **298.787 ± 1.813** | 372.912 ± 11.573 | 893.078 ± 5.167 | 1047.785 ± 273.174 | 612.668 ± 10.822 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 2.929 ± 0.024 | **2.910 ± 0.006** | 4.114 ± 0.069 | 4.816 ± 0.160 | 9.826 ± 4.943 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.415 ± 0.014 | **0.404 ± 0.016** | 0.656 ± 0.014 | 0.840 ± 0.053 | 0.989 ± 1.497 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.742 ± 0.005 | 0.742 ± 0.012 | **0.223 ± 0.030** | 0.575 ± 0.052 | 3.882 ± 2.083 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.985 ± 0.011 | 0.742 ± 0.008 | **0.200 ± 0.016** | 0.590 ± 0.042 | 5.662 ± 6.553 |
| bin_elementwise_mul_2048x2048 | 2.075 ± 0.105 | **1.847 ± 0.081** | 16.862 ± 0.606 | 18.628 ± 0.531 | 19.760 ± 4.344 |
| bin_elementwise_mul_512x512 | 0.126 ± 0.002 | **0.121 ± 0.010** | 0.144 ± 0.008 | 0.364 ± 0.044 | 0.167 ± 0.793 |
| bin_matmul_1024 | **48.429 ± 0.984** | 48.593 ± 0.661 | 60.514 ± 0.621 | 64.490 ± 0.400 | 70.000 ± 7.530 |
| bin_matmul_256 | 0.760 ± 0.019 | **0.716 ± 0.017** | 1.350 ± 0.017 | 1.173 ± 0.054 | 1.281 ± 0.872 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.012 ± 0.000 | **0.005 ± 0.000** | 0.037 ± 0.005 | 0.201 ± 0.025 | 0.013 ± 0.002 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.042 ± 0.001 | **0.026 ± 0.001** | 0.147 ± 0.010 | 0.227 ± 0.021 | 0.053 ± 0.003 |
| bin_omeinsum_matmul_10x10 | 0.015 ± 0.001 | **0.006 ± 0.007** | 0.034 ± 0.002 | 0.154 ± 0.037 | 0.027 ± 0.001 |
| bin_outer_product_4096 | 65.683 ± 0.781 | 64.364 ± 1.083 | **54.952 ± 0.625** | 57.790 ± 1.542 | 319.001 ± 43.957 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 50.869 ± 0.680 | **49.889 ± 0.457** | 63.736 ± 0.591 | 66.987 ± 3.698 | 64.242 ± 11.959 |
| gm_queen5_5_3.wcsp | **2278.544 ± 20.175** | 2317.180 ± 30.181 | 2570.763 ± 168.842 | 2905.166 ± 21.133 | 3427.166 ± 90.630 |
| lm_batch_likelihood_brackets_4_4d | 28.678 ± 0.816 | 31.556 ± 0.350 | 36.811 ± 0.781 | **16.190 ± 1.029** | 37.040 ± 47.530 |
| lm_batch_likelihood_sentence_3_12d | **57.710 ± 0.968** | 94.197 ± 1.509 | 67.866 ± 1.319 | 128.874 ± 3.120 | 121.988 ± 52.151 |
| lm_batch_likelihood_sentence_4_4d | 27.983 ± 1.189 | 35.639 ± 0.757 | 39.002 ± 0.687 | **16.456 ± 0.789** | 44.682 ± 10.479 |
| nary_matmul_chain_64 | **0.042 ± 0.001** | 0.047 ± 0.017 | 0.080 ± 0.009 | 0.200 ± 0.032 | 0.074 ± 0.014 |
| str_matrix_chain_multiplication_100 | **12.557 ± 0.251** | 13.906 ± 0.463 | 16.149 ± 0.345 | 15.059 ± 0.615 | 17.636 ± 0.840 |
| str_mps_varying_inner_product_200 | **15.228 ± 0.210** | 15.849 ± 0.322 | 25.904 ± 0.215 | 24.743 ± 0.544 | 26.289 ± 1.601 |
| str_nw_mera_closed_120 | 1341.690 ± 8.063 | **1312.248 ± 31.957** | 1604.853 ± 20.726 | 2130.627 ± 36.080 | 1549.010 ± 36.592 |
| str_nw_mera_open_26 | **1095.159 ± 10.825** | 1498.486 ± 21.526 | 1292.020 ± 13.739 | 2047.346 ± 16.999 | 1677.763 ± 49.510 |
| tensornetwork_permutation_focus_step409_316 | **302.507 ± 3.553** | 454.272 ± 28.241 | 928.171 ± 3.176 | 1045.818 ± 114.394 | 614.518 ± 31.714 |
| tensornetwork_permutation_light_415 | **298.787 ± 1.813** | 372.912 ± 11.573 | 893.078 ± 5.167 | 1047.785 ± 273.174 | 612.668 ± 10.822 |

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261231_183706/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261231_183706/run.yaml`
- Timestamp: `2026-12-31T18:37:06.691742+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261231_183706`.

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

- `data/results/amd-cpu/cpu/einsum/20261231_183706/jax_cpu_t4_20261231_183706.log`
- `data/results/amd-cpu/cpu/einsum/20261231_183706/julia_omeinsum_t4_20261231_183706.log`
- `data/results/amd-cpu/cpu/einsum/20261231_183706/pytorch_cpu_t4_20261231_183706.log`
- `data/results/amd-cpu/cpu/einsum/20261231_183706/tenferro_eager_t4_20261231_183706.log`
- `data/results/amd-cpu/cpu/einsum/20261231_183706/tenferro_trace_t4_20261231_183706.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 6.473 ± 1.758 | **1.575 ± 0.012** | 2.402 ± 0.169 | 2.994 ± 0.627 | 12.033 ± 9.329 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.481 ± 0.030 | 0.462 ± 0.015 | **0.379 ± 0.016** | 0.795 ± 0.028 | 1.014 ± 0.104 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 1.949 ± 0.047 | 0.319 ± 0.014 | **0.183 ± 0.048** | 0.462 ± 0.042 | 3.943 ± 3.697 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 1.907 ± 0.862 | 0.320 ± 0.018 | **0.178 ± 0.014** | 0.464 ± 0.058 | 4.934 ± 6.304 |
| bin_elementwise_mul_2048x2048 | 4.184 ± 1.669 | **0.835 ± 0.023** | 6.499 ± 0.154 | 9.954 ± 0.437 | 20.481 ± 1.141 |
| bin_elementwise_mul_512x512 | 0.161 ± 0.024 | 0.131 ± 0.032 | **0.120 ± 0.014** | 0.405 ± 0.066 | 0.209 ± 0.775 |
| bin_matmul_1024 | 26.987 ± 0.161 | **22.771 ± 0.148** | 36.192 ± 0.687 | 37.127 ± 4.139 | 45.669 ± 8.635 |
| bin_matmul_256 | 1.989 ± 0.049 | **0.382 ± 0.010** | 0.860 ± 0.007 | 0.973 ± 0.043 | 0.966 ± 0.050 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.018 ± 0.000 | **0.008 ± 0.000** | 0.054 ± 0.007 | 0.220 ± 0.040 | 0.013 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.055 ± 0.004 | **0.040 ± 0.003** | 0.226 ± 0.017 | 0.321 ± 0.032 | 0.053 ± 0.004 |
| bin_omeinsum_matmul_10x10 | 0.023 ± 0.003 | **0.010 ± 0.000** | 0.048 ± 0.007 | 0.211 ± 0.038 | 0.028 ± 0.001 |
| bin_outer_product_4096 | 46.291 ± 4.418 | 22.830 ± 1.003 | **19.459 ± 0.514** | 36.337 ± 0.593 | 304.483 ± 31.922 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 24.888 ± 0.168 | **24.691 ± 0.226** | 31.424 ± 0.676 | 38.513 ± 1.467 | 43.457 ± 20.503 |
| gm_queen5_5_3.wcsp | 3338.429 ± 36.540 | 4155.831 ± 80.298 | **2763.995 ± 37.985** | 5513.817 ± 198.060 | 8870.056 ± 200.516 |
| lm_batch_likelihood_brackets_4_4d | 18.672 ± 0.814 | 23.509 ± 0.194 | **17.325 ± 0.523** | 24.587 ± 0.946 | 47.652 ± 19.878 |
| lm_batch_likelihood_sentence_3_12d | **28.434 ± 0.374** | 50.426 ± 2.633 | 35.819 ± 1.712 | 53.590 ± 9.054 | 75.192 ± 23.956 |
| lm_batch_likelihood_sentence_4_4d | 19.848 ± 0.317 | 24.292 ± 0.307 | **18.622 ± 0.453** | 24.917 ± 1.331 | 48.774 ± 15.515 |
| nary_matmul_chain_64 | 0.072 ± 0.001 | **0.064 ± 0.001** | 0.096 ± 0.025 | 0.203 ± 0.019 | 0.145 ± 0.028 |
| str_matrix_chain_multiplication_100 | **6.651 ± 0.545** | 7.931 ± 0.557 | 11.051 ± 0.112 | 15.818 ± 0.928 | 17.646 ± 0.458 |
| str_mps_varying_inner_product_200 | **25.853 ± 0.644** | 29.107 ± 0.511 | 26.342 ± 0.310 | 31.614 ± 1.855 | 34.219 ± 7.634 |
| str_nw_mera_closed_120 | **697.392 ± 14.541** | 757.864 ± 24.063 | 983.721 ± 19.644 | 1190.200 ± 23.215 | 1238.678 ± 50.225 |
| str_nw_mera_open_26 | 633.826 ± 10.950 | 721.591 ± 12.201 | **605.662 ± 19.718** | 962.881 ± 20.782 | 1266.335 ± 37.467 |
| tensornetwork_permutation_focus_step409_316 | **187.698 ± 1.209** | 221.656 ± 17.927 | 354.655 ± 84.313 | 433.550 ± 22.403 | 573.689 ± 40.690 |
| tensornetwork_permutation_light_415 | 186.477 ± 1.529 | **171.076 ± 7.814** | 348.475 ± 6.033 | 449.729 ± 22.416 | 583.306 ± 26.839 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 6.473 ± 1.758 | **1.575 ± 0.012** | 2.402 ± 0.169 | 2.994 ± 0.627 | 12.033 ± 9.329 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.481 ± 0.030 | 0.462 ± 0.015 | **0.379 ± 0.016** | 0.795 ± 0.028 | 1.014 ± 0.104 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 1.949 ± 0.047 | 0.319 ± 0.014 | **0.183 ± 0.048** | 0.462 ± 0.042 | 3.943 ± 3.697 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 1.907 ± 0.862 | 0.320 ± 0.018 | **0.178 ± 0.014** | 0.464 ± 0.058 | 4.934 ± 6.304 |
| bin_elementwise_mul_2048x2048 | 4.184 ± 1.669 | **0.835 ± 0.023** | 6.499 ± 0.154 | 9.954 ± 0.437 | 20.481 ± 1.141 |
| bin_elementwise_mul_512x512 | 0.161 ± 0.024 | 0.131 ± 0.032 | **0.120 ± 0.014** | 0.405 ± 0.066 | 0.209 ± 0.775 |
| bin_matmul_1024 | 26.987 ± 0.161 | **22.771 ± 0.148** | 36.192 ± 0.687 | 37.127 ± 4.139 | 45.669 ± 8.635 |
| bin_matmul_256 | 1.989 ± 0.049 | **0.382 ± 0.010** | 0.860 ± 0.007 | 0.973 ± 0.043 | 0.966 ± 0.050 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.018 ± 0.000 | **0.008 ± 0.000** | 0.054 ± 0.007 | 0.220 ± 0.040 | 0.013 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.055 ± 0.004 | **0.040 ± 0.003** | 0.226 ± 0.017 | 0.321 ± 0.032 | 0.053 ± 0.004 |
| bin_omeinsum_matmul_10x10 | 0.023 ± 0.003 | **0.010 ± 0.000** | 0.048 ± 0.007 | 0.211 ± 0.038 | 0.028 ± 0.001 |
| bin_outer_product_4096 | 46.291 ± 4.418 | 22.830 ± 1.003 | **19.459 ± 0.514** | 36.337 ± 0.593 | 304.483 ± 31.922 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 24.888 ± 0.168 | **24.691 ± 0.226** | 31.424 ± 0.676 | 38.513 ± 1.467 | 43.457 ± 20.503 |
| gm_queen5_5_3.wcsp | **1049.756 ± 8.495** | 1146.683 ± 17.720 | 1155.689 ± 10.316 | 1914.299 ± 40.436 | 3169.945 ± 57.044 |
| lm_batch_likelihood_brackets_4_4d | 18.747 ± 0.371 | 21.739 ± 0.605 | **18.639 ± 0.364** | 25.426 ± 2.872 | 47.580 ± 19.423 |
| lm_batch_likelihood_sentence_3_12d | **29.494 ± 0.992** | 51.443 ± 1.027 | 33.802 ± 0.881 | 50.905 ± 8.302 | 97.775 ± 60.185 |
| lm_batch_likelihood_sentence_4_4d | **17.109 ± 0.362** | 23.068 ± 0.451 | 19.199 ± 0.403 | 26.526 ± 2.705 | 50.599 ± 10.318 |
| nary_matmul_chain_64 | 0.072 ± 0.001 | **0.064 ± 0.001** | 0.096 ± 0.025 | 0.203 ± 0.019 | 0.145 ± 0.028 |
| str_matrix_chain_multiplication_100 | **6.973 ± 0.293** | 9.010 ± 0.498 | 11.061 ± 0.308 | 15.655 ± 1.085 | 15.141 ± 1.488 |
| str_mps_varying_inner_product_200 | **28.940 ± 0.238** | 32.071 ± 0.533 | 29.116 ± 0.591 | 32.130 ± 0.940 | 29.936 ± 6.899 |
| str_nw_mera_closed_120 | 730.555 ± 16.896 | **700.725 ± 25.473** | 787.569 ± 6.027 | 993.385 ± 32.432 | 938.921 ± 50.951 |
| str_nw_mera_open_26 | 633.806 ± 12.047 | 762.666 ± 10.097 | **606.812 ± 11.170** | 976.956 ± 32.369 | 1249.152 ± 48.018 |
| tensornetwork_permutation_focus_step409_316 | **187.698 ± 1.209** | 221.656 ± 17.927 | 354.655 ± 84.313 | 433.550 ± 22.403 | 573.689 ± 40.690 |
| tensornetwork_permutation_light_415 | 186.477 ± 1.529 | **171.076 ± 7.814** | 348.475 ± 6.033 | 449.729 ± 22.416 | 583.306 ± 26.839 |
