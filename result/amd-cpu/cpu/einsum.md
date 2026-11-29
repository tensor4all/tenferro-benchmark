# CPU Einsum Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `1ba9f33521691170c763dfce9b6c9bb56ca523c2`
- Benchmark commit: `e2e5dceeba8716fff613ceea5392ebd4fa73bd31`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261129_175215/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261129_175215/run.yaml`
- Timestamp: `2026-11-29T17:52:15.773272+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261129_175215`.

- tenferro-rs commit: `1ba9f33521691170c763dfce9b6c9bb56ca523c2`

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

- `data/results/amd-cpu/cpu/einsum/20261129_175215/jax_cpu_t1_20261129_175215.log`
- `data/results/amd-cpu/cpu/einsum/20261129_175215/julia_omeinsum_t1_20261129_175215.log`
- `data/results/amd-cpu/cpu/einsum/20261129_175215/pytorch_cpu_t1_20261129_175215.log`
- `data/results/amd-cpu/cpu/einsum/20261129_175215/tenferro_eager_t1_20261129_175215.log`
- `data/results/amd-cpu/cpu/einsum/20261129_175215/tenferro_trace_t1_20261129_175215.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 4.015 ± 0.051 | **2.929 ± 0.008** | 4.639 ± 0.531 | 4.418 ± 0.084 | 10.037 ± 4.487 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.547 ± 0.022 | **0.415 ± 0.010** | 0.668 ± 0.018 | 0.860 ± 0.017 | 0.994 ± 1.489 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.747 ± 0.011 | 0.746 ± 0.015 | **0.262 ± 0.029** | 0.618 ± 0.024 | 3.907 ± 2.127 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 1.193 ± 0.012 | 0.756 ± 0.012 | **0.200 ± 0.033** | 0.561 ± 0.016 | 6.339 ± 5.381 |
| bin_elementwise_mul_2048x2048 | **2.063 ± 0.079** | 2.198 ± 0.186 | 17.208 ± 1.014 | 18.066 ± 0.648 | 19.278 ± 4.505 |
| bin_elementwise_mul_512x512 | **0.135 ± 0.002** | 0.144 ± 0.010 | 0.172 ± 0.010 | 0.365 ± 0.020 | 0.205 ± 0.824 |
| bin_matmul_1024 | 129.206 ± 0.514 | **49.126 ± 0.528** | 61.665 ± 0.616 | 65.748 ± 2.605 | 71.645 ± 5.918 |
| bin_matmul_256 | 1.214 ± 0.039 | **0.771 ± 0.004** | 1.357 ± 0.018 | 1.208 ± 0.039 | 1.247 ± 0.315 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | **0.010 ± 0.000** | **0.010 ± 0.000** | 0.035 ± 0.007 | 0.202 ± 0.019 | 0.013 ± 0.002 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.037 ± 0.001 | **0.033 ± 0.002** | 0.145 ± 0.007 | 0.231 ± 0.018 | 0.068 ± 0.045 |
| bin_omeinsum_matmul_10x10 | 0.018 ± 0.001 | **0.015 ± 0.001** | 0.034 ± 0.003 | 0.143 ± 0.017 | 0.026 ± 0.002 |
| bin_outer_product_4096 | 69.282 ± 0.400 | 67.466 ± 1.190 | **58.185 ± 2.070** | 59.339 ± 1.080 | 316.595 ± 43.582 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 52.726 ± 1.167 | **50.018 ± 0.374** | 62.976 ± 0.326 | 66.482 ± 2.304 | 67.832 ± 4.882 |
| gm_queen5_5_3.wcsp | **5558.303 ± 106.545** | 5724.215 ± 41.054 | 6338.660 ± 94.404 | 8575.469 ± 47.033 | 9385.554 ± 153.896 |
| lm_batch_likelihood_brackets_4_4d | 23.161 ± 1.382 | 31.624 ± 1.203 | 36.353 ± 1.012 | **17.566 ± 0.564** | 34.413 ± 12.935 |
| lm_batch_likelihood_sentence_3_12d | **55.285 ± 1.342** | 92.844 ± 4.770 | 69.344 ± 1.737 | 101.456 ± 2.047 | 78.347 ± 13.915 |
| lm_batch_likelihood_sentence_4_4d | 25.486 ± 0.894 | 32.967 ± 1.183 | 37.808 ± 0.696 | **18.107 ± 0.730** | 38.155 ± 8.990 |
| nary_matmul_chain_64 | 0.043 ± 0.001 | **0.035 ± 0.014** | 0.079 ± 0.004 | 0.196 ± 0.015 | 0.071 ± 0.003 |
| str_matrix_chain_multiplication_100 | **12.467 ± 0.427** | 13.489 ± 0.338 | 15.732 ± 0.156 | 15.305 ± 0.247 | 16.632 ± 0.216 |
| str_mps_varying_inner_product_200 | **14.734 ± 0.381** | 15.330 ± 0.142 | 27.094 ± 0.201 | 24.136 ± 0.344 | 25.442 ± 1.522 |
| str_nw_mera_closed_120 | **1351.607 ± 19.138** | 1440.571 ± 9.732 | 1988.644 ± 15.178 | 2525.403 ± 26.101 | 1904.575 ± 24.304 |
| str_nw_mera_open_26 | **1091.048 ± 5.966** | 1511.410 ± 20.301 | 1293.038 ± 15.303 | 1973.578 ± 20.886 | 1705.803 ± 7.658 |
| tensornetwork_permutation_focus_step409_316 | **305.355 ± 3.644** | 434.626 ± 3.022 | 925.681 ± 5.467 | 1254.242 ± 134.892 | 585.337 ± 29.848 |
| tensornetwork_permutation_light_415 | **300.445 ± 4.757** | 366.526 ± 3.651 | 886.086 ± 7.918 | 1170.883 ± 236.976 | 589.808 ± 16.365 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 4.015 ± 0.051 | **2.929 ± 0.008** | 4.639 ± 0.531 | 4.418 ± 0.084 | 10.037 ± 4.487 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.547 ± 0.022 | **0.415 ± 0.010** | 0.668 ± 0.018 | 0.860 ± 0.017 | 0.994 ± 1.489 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.747 ± 0.011 | 0.746 ± 0.015 | **0.262 ± 0.029** | 0.618 ± 0.024 | 3.907 ± 2.127 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 1.193 ± 0.012 | 0.756 ± 0.012 | **0.200 ± 0.033** | 0.561 ± 0.016 | 6.339 ± 5.381 |
| bin_elementwise_mul_2048x2048 | **2.063 ± 0.079** | 2.198 ± 0.186 | 17.208 ± 1.014 | 18.066 ± 0.648 | 19.278 ± 4.505 |
| bin_elementwise_mul_512x512 | **0.135 ± 0.002** | 0.144 ± 0.010 | 0.172 ± 0.010 | 0.365 ± 0.020 | 0.205 ± 0.824 |
| bin_matmul_1024 | 129.206 ± 0.514 | **49.126 ± 0.528** | 61.665 ± 0.616 | 65.748 ± 2.605 | 71.645 ± 5.918 |
| bin_matmul_256 | 1.214 ± 0.039 | **0.771 ± 0.004** | 1.357 ± 0.018 | 1.208 ± 0.039 | 1.247 ± 0.315 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | **0.010 ± 0.000** | **0.010 ± 0.000** | 0.035 ± 0.007 | 0.202 ± 0.019 | 0.013 ± 0.002 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.037 ± 0.001 | **0.033 ± 0.002** | 0.145 ± 0.007 | 0.231 ± 0.018 | 0.068 ± 0.045 |
| bin_omeinsum_matmul_10x10 | 0.018 ± 0.001 | **0.015 ± 0.001** | 0.034 ± 0.003 | 0.143 ± 0.017 | 0.026 ± 0.002 |
| bin_outer_product_4096 | 69.282 ± 0.400 | 67.466 ± 1.190 | **58.185 ± 2.070** | 59.339 ± 1.080 | 316.595 ± 43.582 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 52.726 ± 1.167 | **50.018 ± 0.374** | 62.976 ± 0.326 | 66.482 ± 2.304 | 67.832 ± 4.882 |
| gm_queen5_5_3.wcsp | **1883.309 ± 18.278** | 2259.257 ± 23.503 | 2412.109 ± 26.298 | 2863.216 ± 23.901 | 3410.585 ± 61.842 |
| lm_batch_likelihood_brackets_4_4d | 23.216 ± 0.507 | 29.626 ± 0.819 | 37.416 ± 0.594 | **15.830 ± 0.896** | 35.321 ± 44.092 |
| lm_batch_likelihood_sentence_3_12d | **57.138 ± 1.953** | 120.088 ± 3.862 | 69.377 ± 1.776 | 103.532 ± 2.565 | 112.930 ± 36.300 |
| lm_batch_likelihood_sentence_4_4d | 24.304 ± 0.906 | 33.334 ± 1.434 | 40.036 ± 1.160 | **17.755 ± 0.650** | 36.906 ± 9.632 |
| nary_matmul_chain_64 | 0.043 ± 0.001 | **0.035 ± 0.014** | 0.079 ± 0.004 | 0.196 ± 0.015 | 0.071 ± 0.003 |
| str_matrix_chain_multiplication_100 | **13.792 ± 0.317** | 14.435 ± 0.550 | 16.009 ± 0.428 | 18.646 ± 0.386 | 16.781 ± 0.543 |
| str_mps_varying_inner_product_200 | 16.784 ± 0.337 | **15.761 ± 0.449** | 25.801 ± 0.322 | 24.515 ± 0.429 | 25.418 ± 9.785 |
| str_nw_mera_closed_120 | 1337.191 ± 13.201 | **1292.504 ± 11.544** | 1573.147 ± 7.989 | 2108.133 ± 1.602 | 1543.534 ± 19.289 |
| str_nw_mera_open_26 | **1107.436 ± 13.411** | 1530.573 ± 22.821 | 1301.432 ± 14.221 | 2063.618 ± 28.607 | 1702.892 ± 19.122 |
| tensornetwork_permutation_focus_step409_316 | **305.355 ± 3.644** | 434.626 ± 3.022 | 925.681 ± 5.467 | 1254.242 ± 134.892 | 585.337 ± 29.848 |
| tensornetwork_permutation_light_415 | **300.445 ± 4.757** | 366.526 ± 3.651 | 886.086 ± 7.918 | 1170.883 ± 236.976 | 589.808 ± 16.365 |

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261129_183253/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261129_183253/run.yaml`
- Timestamp: `2026-11-29T18:32:53.207142+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261129_183253`.

- tenferro-rs commit: `1ba9f33521691170c763dfce9b6c9bb56ca523c2`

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

- `data/results/amd-cpu/cpu/einsum/20261129_183253/jax_cpu_t4_20261129_183253.log`
- `data/results/amd-cpu/cpu/einsum/20261129_183253/julia_omeinsum_t4_20261129_183253.log`
- `data/results/amd-cpu/cpu/einsum/20261129_183253/pytorch_cpu_t4_20261129_183253.log`
- `data/results/amd-cpu/cpu/einsum/20261129_183253/tenferro_eager_t4_20261129_183253.log`
- `data/results/amd-cpu/cpu/einsum/20261129_183253/tenferro_trace_t4_20261129_183253.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 2.440 ± 0.025 | **1.722 ± 0.009** | 2.514 ± 2.291 | 2.975 ± 0.714 | 9.278 ± 3.527 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.583 ± 0.013 | 0.471 ± 0.034 | **0.394 ± 0.077** | 0.862 ± 0.021 | 0.986 ± 0.868 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.432 ± 0.014 | 0.427 ± 0.013 | **0.173 ± 0.039** | 0.486 ± 0.027 | 2.900 ± 3.647 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.302 ± 0.013 | 0.436 ± 0.020 | **0.152 ± 0.045** | 0.466 ± 0.025 | 6.022 ± 7.174 |
| bin_elementwise_mul_2048x2048 | 0.984 ± 0.048 | **0.913 ± 0.038** | 5.855 ± 0.140 | 9.927 ± 0.160 | 20.302 ± 4.019 |
| bin_elementwise_mul_512x512 | 0.119 ± 0.015 | **0.114 ± 0.004** | 0.158 ± 0.008 | 0.400 ± 0.029 | 0.191 ± 0.811 |
| bin_matmul_1024 | 44.275 ± 1.112 | **22.895 ± 0.148** | 38.170 ± 0.346 | 36.149 ± 0.232 | 49.877 ± 10.891 |
| bin_matmul_256 | 0.593 ± 0.014 | **0.458 ± 0.014** | 0.864 ± 0.007 | 0.837 ± 0.048 | 0.943 ± 0.052 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.016 ± 0.001 | **0.010 ± 0.000** | 0.053 ± 0.005 | 0.203 ± 0.022 | 0.013 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.051 ± 0.003 | **0.049 ± 0.003** | 0.223 ± 0.014 | 0.307 ± 0.028 | 0.051 ± 0.004 |
| bin_omeinsum_matmul_10x10 | 0.028 ± 0.003 | **0.015 ± 0.001** | 0.048 ± 0.002 | 0.191 ± 0.031 | 0.026 ± 0.001 |
| bin_outer_product_4096 | 22.218 ± 0.472 | 21.884 ± 0.640 | **19.341 ± 0.354** | 31.213 ± 1.199 | 308.738 ± 37.552 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 24.780 ± 0.080 | **23.938 ± 0.142** | 31.234 ± 0.631 | 40.517 ± 3.307 | 44.741 ± 13.026 |
| gm_queen5_5_3.wcsp | 3361.404 ± 54.762 | 4013.257 ± 93.694 | **2677.268 ± 22.510** | 5442.876 ± 150.856 | 8677.190 ± 258.012 |
| lm_batch_likelihood_brackets_4_4d | 17.871 ± 0.312 | 23.021 ± 0.270 | **17.469 ± 0.462** | 23.900 ± 2.501 | 43.231 ± 22.984 |
| lm_batch_likelihood_sentence_3_12d | **30.526 ± 0.749** | 53.871 ± 0.812 | 35.966 ± 1.005 | 53.671 ± 5.013 | 78.375 ± 12.917 |
| lm_batch_likelihood_sentence_4_4d | **18.626 ± 0.477** | 23.122 ± 0.312 | 18.750 ± 0.350 | 23.807 ± 1.171 | 47.915 ± 16.929 |
| nary_matmul_chain_64 | 0.068 ± 0.004 | **0.065 ± 0.001** | 0.091 ± 0.023 | 0.195 ± 0.018 | 0.145 ± 0.051 |
| str_matrix_chain_multiplication_100 | **8.285 ± 0.189** | 10.101 ± 0.147 | 11.174 ± 0.469 | 15.598 ± 0.774 | 14.421 ± 0.961 |
| str_mps_varying_inner_product_200 | 26.792 ± 0.498 | 29.378 ± 0.421 | 26.911 ± 0.394 | 31.322 ± 0.949 | **26.642 ± 5.797** |
| str_nw_mera_closed_120 | **688.424 ± 10.310** | 744.139 ± 13.793 | 969.692 ± 11.272 | 1168.506 ± 33.273 | 1215.677 ± 52.503 |
| str_nw_mera_open_26 | 633.624 ± 9.374 | 744.966 ± 17.269 | **596.055 ± 13.893** | 942.669 ± 19.774 | 1203.990 ± 63.220 |
| tensornetwork_permutation_focus_step409_316 | **185.837 ± 1.546** | 200.789 ± 2.480 | 348.753 ± 3.428 | 452.707 ± 77.936 | 532.087 ± 29.444 |
| tensornetwork_permutation_light_415 | 186.015 ± 1.253 | **161.435 ± 0.773** | 346.118 ± 17.782 | 461.452 ± 51.477 | 540.066 ± 38.442 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 2.440 ± 0.025 | **1.722 ± 0.009** | 2.514 ± 2.291 | 2.975 ± 0.714 | 9.278 ± 3.527 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.583 ± 0.013 | 0.471 ± 0.034 | **0.394 ± 0.077** | 0.862 ± 0.021 | 0.986 ± 0.868 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.432 ± 0.014 | 0.427 ± 0.013 | **0.173 ± 0.039** | 0.486 ± 0.027 | 2.900 ± 3.647 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.302 ± 0.013 | 0.436 ± 0.020 | **0.152 ± 0.045** | 0.466 ± 0.025 | 6.022 ± 7.174 |
| bin_elementwise_mul_2048x2048 | 0.984 ± 0.048 | **0.913 ± 0.038** | 5.855 ± 0.140 | 9.927 ± 0.160 | 20.302 ± 4.019 |
| bin_elementwise_mul_512x512 | 0.119 ± 0.015 | **0.114 ± 0.004** | 0.158 ± 0.008 | 0.400 ± 0.029 | 0.191 ± 0.811 |
| bin_matmul_1024 | 44.275 ± 1.112 | **22.895 ± 0.148** | 38.170 ± 0.346 | 36.149 ± 0.232 | 49.877 ± 10.891 |
| bin_matmul_256 | 0.593 ± 0.014 | **0.458 ± 0.014** | 0.864 ± 0.007 | 0.837 ± 0.048 | 0.943 ± 0.052 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.016 ± 0.001 | **0.010 ± 0.000** | 0.053 ± 0.005 | 0.203 ± 0.022 | 0.013 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.051 ± 0.003 | **0.049 ± 0.003** | 0.223 ± 0.014 | 0.307 ± 0.028 | 0.051 ± 0.004 |
| bin_omeinsum_matmul_10x10 | 0.028 ± 0.003 | **0.015 ± 0.001** | 0.048 ± 0.002 | 0.191 ± 0.031 | 0.026 ± 0.001 |
| bin_outer_product_4096 | 22.218 ± 0.472 | 21.884 ± 0.640 | **19.341 ± 0.354** | 31.213 ± 1.199 | 308.738 ± 37.552 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 24.780 ± 0.080 | **23.938 ± 0.142** | 31.234 ± 0.631 | 40.517 ± 3.307 | 44.741 ± 13.026 |
| gm_queen5_5_3.wcsp | **922.694 ± 22.185** | 1111.391 ± 26.957 | 1131.504 ± 20.530 | 1886.076 ± 39.413 | 3146.254 ± 72.630 |
| lm_batch_likelihood_brackets_4_4d | **17.815 ± 0.387** | 21.890 ± 0.220 | 18.216 ± 0.301 | 23.765 ± 1.291 | 49.334 ± 33.994 |
| lm_batch_likelihood_sentence_3_12d | **30.464 ± 0.801** | 61.253 ± 0.990 | 60.511 ± 1.529 | 57.713 ± 8.923 | 85.640 ± 57.971 |
| lm_batch_likelihood_sentence_4_4d | **16.850 ± 0.769** | 22.774 ± 0.200 | 18.651 ± 0.688 | 23.661 ± 1.375 | 49.920 ± 14.270 |
| nary_matmul_chain_64 | 0.068 ± 0.004 | **0.065 ± 0.001** | 0.091 ± 0.023 | 0.195 ± 0.018 | 0.145 ± 0.051 |
| str_matrix_chain_multiplication_100 | **8.502 ± 0.316** | 9.877 ± 0.114 | 10.799 ± 0.122 | 14.886 ± 1.042 | 14.722 ± 4.788 |
| str_mps_varying_inner_product_200 | 30.527 ± 0.337 | 31.436 ± 0.274 | **28.674 ± 0.182** | 31.883 ± 1.045 | 30.551 ± 5.958 |
| str_nw_mera_closed_120 | 723.345 ± 6.248 | **677.781 ± 13.682** | 771.250 ± 18.660 | 992.499 ± 30.407 | 968.952 ± 59.991 |
| str_nw_mera_open_26 | 634.551 ± 8.532 | 751.423 ± 6.945 | **605.941 ± 15.752** | 979.311 ± 38.313 | 1238.412 ± 73.521 |
| tensornetwork_permutation_focus_step409_316 | **185.837 ± 1.546** | 200.789 ± 2.480 | 348.753 ± 3.428 | 452.707 ± 77.936 | 532.087 ± 29.444 |
| tensornetwork_permutation_light_415 | 186.015 ± 1.253 | **161.435 ± 0.773** | 346.118 ± 17.782 | 461.452 ± 51.477 | 540.066 ± 38.442 |
