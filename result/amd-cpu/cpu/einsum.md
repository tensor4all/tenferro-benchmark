# CPU Einsum Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `1ba9f33521691170c763dfce9b6c9bb56ca523c2`
- Benchmark commit: `d6cec71db99b06c18cedb6c1ed29639e47bfa54f`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261128_175200/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261128_175200/run.yaml`
- Timestamp: `2026-11-28T17:52:00.739376+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261128_175200`.

- tenferro-rs commit: `1ba9f33521691170c763dfce9b6c9bb56ca523c2`

### CPU Information

- Model: `AMD EPYC 9V45 96-Core Processor`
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

- `data/results/amd-cpu/cpu/einsum/20261128_175200/jax_cpu_t1_20261128_175200.log`
- `data/results/amd-cpu/cpu/einsum/20261128_175200/julia_omeinsum_t1_20261128_175200.log`
- `data/results/amd-cpu/cpu/einsum/20261128_175200/pytorch_cpu_t1_20261128_175200.log`
- `data/results/amd-cpu/cpu/einsum/20261128_175200/tenferro_eager_t1_20261128_175200.log`
- `data/results/amd-cpu/cpu/einsum/20261128_175200/tenferro_trace_t1_20261128_175200.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.600 ± 0.035 | **1.199 ± 0.016** | 3.586 ± 0.046 | 3.023 ± 0.126 | 6.476 ± 4.210 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.230 ± 0.003 | **0.158 ± 0.004** | 0.437 ± 0.055 | 0.481 ± 0.029 | 0.522 ± 1.123 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.468 ± 0.019 | 0.472 ± 0.011 | **0.094 ± 0.009** | 0.299 ± 0.050 | 2.482 ± 2.701 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 1.297 ± 0.020 | 0.464 ± 0.011 | **0.095 ± 0.004** | 0.286 ± 0.022 | 4.870 ± 4.958 |
| bin_elementwise_mul_2048x2048 | **1.669 ± 0.083** | 1.696 ± 0.068 | 12.774 ± 0.103 | 16.474 ± 0.303 | 16.469 ± 6.079 |
| bin_elementwise_mul_512x512 | **0.066 ± 0.001** | 0.071 ± 0.014 | 0.078 ± 0.007 | 0.206 ± 0.050 | 0.093 ± 0.684 |
| bin_matmul_1024 | 28.876 ± 0.290 | **19.727 ± 2.325** | 46.709 ± 1.035 | 42.094 ± 0.755 | 43.386 ± 6.002 |
| bin_matmul_256 | 0.345 ± 0.014 | **0.291 ± 0.015** | 0.908 ± 0.045 | 0.725 ± 0.026 | 1.320 ± 0.724 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.006 ± 0.000 | **0.005 ± 0.000** | 0.022 ± 0.008 | 0.084 ± 0.010 | 0.011 ± 0.002 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.016 ± 0.000** | **0.016 ± 0.001** | 0.070 ± 0.002 | 0.123 ± 0.017 | 0.066 ± 0.025 |
| bin_omeinsum_matmul_10x10 | 0.010 ± 0.000 | **0.007 ± 0.002** | 0.014 ± 0.003 | 0.055 ± 0.010 | 0.016 ± 0.001 |
| bin_outer_product_4096 | 48.633 ± 0.313 | 49.954 ± 0.539 | **43.906 ± 0.696** | 50.190 ± 1.223 | 270.330 ± 49.463 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 21.974 ± 0.911 | **20.837 ± 1.016** | 48.834 ± 0.607 | 42.722 ± 0.668 | 38.460 ± 5.520 |
| gm_queen5_5_3.wcsp | 4968.802 ± 115.317 | 4744.603 ± 146.206 | 5801.875 ± 131.361 | **4698.951 ± 79.739** | 8292.918 ± 126.477 |
| lm_batch_likelihood_brackets_4_4d | 15.484 ± 0.887 | 20.046 ± 1.168 | 19.737 ± 0.756 | **12.568 ± 0.593** | 21.645 ± 31.698 |
| lm_batch_likelihood_sentence_3_12d | **32.808 ± 0.322** | 54.766 ± 0.894 | 53.563 ± 0.629 | 74.037 ± 1.061 | 59.967 ± 16.314 |
| lm_batch_likelihood_sentence_4_4d | 15.977 ± 0.470 | 22.660 ± 1.155 | 22.896 ± 0.560 | **12.513 ± 3.889** | 19.534 ± 5.485 |
| nary_matmul_chain_64 | 0.018 ± 0.000 | **0.015 ± 0.000** | 0.041 ± 0.001 | 0.084 ± 0.005 | 0.034 ± 0.022 |
| str_matrix_chain_multiplication_100 | **5.461 ± 0.085** | 5.763 ± 0.147 | 12.041 ± 0.212 | 10.686 ± 0.173 | 11.647 ± 0.483 |
| str_mps_varying_inner_product_200 | **9.639 ± 0.139** | 11.099 ± 0.283 | 17.704 ± 0.245 | 16.836 ± 0.302 | 20.856 ± 1.643 |
| str_nw_mera_closed_120 | **725.455 ± 13.545** | 741.872 ± 21.973 | 1604.411 ± 10.579 | 1697.420 ± 32.144 | 1262.805 ± 26.848 |
| str_nw_mera_open_26 | **608.448 ± 12.077** | 878.266 ± 15.023 | 989.258 ± 13.422 | 1423.093 ± 34.440 | 1293.368 ± 40.476 |
| tensornetwork_permutation_focus_step409_316 | **208.196 ± 1.516** | 311.418 ± 9.555 | 665.593 ± 7.714 | 916.085 ± 222.432 | 451.147 ± 13.649 |
| tensornetwork_permutation_light_415 | **205.092 ± 1.746** | 234.705 ± 1.543 | 652.708 ± 4.783 | 721.431 ± 61.155 | 457.627 ± 24.168 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.600 ± 0.035 | **1.199 ± 0.016** | 3.586 ± 0.046 | 3.023 ± 0.126 | 6.476 ± 4.210 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.230 ± 0.003 | **0.158 ± 0.004** | 0.437 ± 0.055 | 0.481 ± 0.029 | 0.522 ± 1.123 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.468 ± 0.019 | 0.472 ± 0.011 | **0.094 ± 0.009** | 0.299 ± 0.050 | 2.482 ± 2.701 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 1.297 ± 0.020 | 0.464 ± 0.011 | **0.095 ± 0.004** | 0.286 ± 0.022 | 4.870 ± 4.958 |
| bin_elementwise_mul_2048x2048 | **1.669 ± 0.083** | 1.696 ± 0.068 | 12.774 ± 0.103 | 16.474 ± 0.303 | 16.469 ± 6.079 |
| bin_elementwise_mul_512x512 | **0.066 ± 0.001** | 0.071 ± 0.014 | 0.078 ± 0.007 | 0.206 ± 0.050 | 0.093 ± 0.684 |
| bin_matmul_1024 | 28.876 ± 0.290 | **19.727 ± 2.325** | 46.709 ± 1.035 | 42.094 ± 0.755 | 43.386 ± 6.002 |
| bin_matmul_256 | 0.345 ± 0.014 | **0.291 ± 0.015** | 0.908 ± 0.045 | 0.725 ± 0.026 | 1.320 ± 0.724 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.006 ± 0.000 | **0.005 ± 0.000** | 0.022 ± 0.008 | 0.084 ± 0.010 | 0.011 ± 0.002 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.016 ± 0.000** | **0.016 ± 0.001** | 0.070 ± 0.002 | 0.123 ± 0.017 | 0.066 ± 0.025 |
| bin_omeinsum_matmul_10x10 | 0.010 ± 0.000 | **0.007 ± 0.002** | 0.014 ± 0.003 | 0.055 ± 0.010 | 0.016 ± 0.001 |
| bin_outer_product_4096 | 48.633 ± 0.313 | 49.954 ± 0.539 | **43.906 ± 0.696** | 50.190 ± 1.223 | 270.330 ± 49.463 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 21.974 ± 0.911 | **20.837 ± 1.016** | 48.834 ± 0.607 | 42.722 ± 0.668 | 38.460 ± 5.520 |
| gm_queen5_5_3.wcsp | **1256.874 ± 23.295** | 1619.535 ± 38.285 | 2470.519 ± 41.547 | 1778.540 ± 44.503 | 2819.085 ± 78.658 |
| lm_batch_likelihood_brackets_4_4d | 13.980 ± 1.091 | 18.439 ± 0.469 | 22.057 ± 0.316 | **11.761 ± 0.240** | 20.046 ± 34.562 |
| lm_batch_likelihood_sentence_3_12d | **37.178 ± 2.448** | 72.805 ± 1.978 | 50.943 ± 0.582 | 104.492 ± 0.847 | 78.371 ± 56.282 |
| lm_batch_likelihood_sentence_4_4d | 13.945 ± 1.091 | 20.781 ± 0.375 | 23.334 ± 0.354 | **11.711 ± 0.189** | 19.865 ± 10.287 |
| nary_matmul_chain_64 | 0.018 ± 0.000 | **0.015 ± 0.000** | 0.041 ± 0.001 | 0.084 ± 0.005 | 0.034 ± 0.022 |
| str_matrix_chain_multiplication_100 | **5.696 ± 0.135** | 5.759 ± 0.195 | 11.632 ± 0.168 | 10.476 ± 0.107 | 11.951 ± 0.773 |
| str_mps_varying_inner_product_200 | 13.155 ± 0.242 | **12.720 ± 0.329** | 15.419 ± 0.618 | 16.566 ± 0.789 | 19.266 ± 10.317 |
| str_nw_mera_closed_120 | 682.011 ± 19.602 | **622.300 ± 15.980** | 1247.619 ± 21.961 | 1350.403 ± 24.894 | 1039.029 ± 59.771 |
| str_nw_mera_open_26 | **616.796 ± 10.059** | 870.761 ± 9.100 | 1015.190 ± 12.274 | 1433.900 ± 12.749 | 1247.318 ± 40.051 |
| tensornetwork_permutation_focus_step409_316 | **208.196 ± 1.516** | 311.418 ± 9.555 | 665.593 ± 7.714 | 916.085 ± 222.432 | 451.147 ± 13.649 |
| tensornetwork_permutation_light_415 | **205.092 ± 1.746** | 234.705 ± 1.543 | 652.708 ± 4.783 | 721.431 ± 61.155 | 457.627 ± 24.168 |

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261128_182228/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261128_182228/run.yaml`
- Timestamp: `2026-11-28T18:22:28.672145+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261128_182228`.

- tenferro-rs commit: `1ba9f33521691170c763dfce9b6c9bb56ca523c2`

### CPU Information

- Model: `AMD EPYC 9V45 96-Core Processor`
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

- `data/results/amd-cpu/cpu/einsum/20261128_182228/jax_cpu_t4_20261128_182228.log`
- `data/results/amd-cpu/cpu/einsum/20261128_182228/julia_omeinsum_t4_20261128_182228.log`
- `data/results/amd-cpu/cpu/einsum/20261128_182228/pytorch_cpu_t4_20261128_182228.log`
- `data/results/amd-cpu/cpu/einsum/20261128_182228/tenferro_eager_t4_20261128_182228.log`
- `data/results/amd-cpu/cpu/einsum/20261128_182228/tenferro_trace_t4_20261128_182228.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.014 ± 0.012 | **0.767 ± 0.021** | 2.130 ± 2.868 | 2.028 ± 0.453 | 9.311 ± 6.371 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.221 ± 0.014 | **0.169 ± 0.010** | 0.241 ± 0.024 | 0.465 ± 0.047 | 0.448 ± 0.383 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.237 ± 0.010 | 0.223 ± 0.011 | **0.070 ± 0.007** | 0.288 ± 0.058 | 0.587 ± 0.296 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.202 ± 0.021 | 0.222 ± 0.007 | **0.067 ± 0.003** | 0.288 ± 0.020 | 4.850 ± 3.597 |
| bin_elementwise_mul_2048x2048 | **0.738 ± 0.042** | 0.815 ± 0.027 | 4.718 ± 0.288 | 8.667 ± 0.253 | 15.609 ± 0.576 |
| bin_elementwise_mul_512x512 | 0.055 ± 0.003 | **0.053 ± 0.003** | 0.055 ± 0.017 | 0.200 ± 0.088 | 0.093 ± 0.665 |
| bin_matmul_1024 | 12.826 ± 0.204 | **10.804 ± 0.106** | 28.919 ± 0.409 | 21.038 ± 0.446 | 35.550 ± 8.684 |
| bin_matmul_256 | 0.214 ± 0.014 | **0.165 ± 0.007** | 0.654 ± 0.039 | 0.471 ± 0.029 | 0.473 ± 0.037 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.009 ± 0.000 | **0.006 ± 0.000** | 0.023 ± 0.002 | 0.088 ± 0.017 | 0.009 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.027 ± 0.000** | 0.028 ± 0.001 | 0.109 ± 0.005 | 0.151 ± 0.033 | 0.055 ± 0.015 |
| bin_omeinsum_matmul_10x10 | 0.022 ± 0.001 | **0.016 ± 0.000** | 0.022 ± 0.006 | 0.073 ± 0.009 | **0.016 ± 0.001** |
| bin_outer_product_4096 | 16.754 ± 0.388 | 16.520 ± 0.453 | **14.625 ± 0.191** | 24.901 ± 1.148 | 226.915 ± 36.634 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 10.696 ± 0.097 | **9.959 ± 0.126** | 25.586 ± 0.380 | 22.671 ± 0.730 | 29.724 ± 11.485 |
| gm_queen5_5_3.wcsp | 2912.388 ± 35.753 | 3071.338 ± 67.867 | **2547.402 ± 41.661** | 3122.652 ± 63.699 | 7717.966 ± 296.119 |
| lm_batch_likelihood_brackets_4_4d | **9.500 ± 0.424** | 13.561 ± 0.358 | 11.101 ± 0.158 | 17.094 ± 0.734 | 24.084 ± 9.916 |
| lm_batch_likelihood_sentence_3_12d | **14.607 ± 0.737** | 27.302 ± 0.706 | 49.020 ± 2.939 | 34.734 ± 4.722 | 47.300 ± 12.100 |
| lm_batch_likelihood_sentence_4_4d | **10.000 ± 0.374** | 14.088 ± 0.361 | 11.067 ± 0.300 | 17.384 ± 0.627 | 29.546 ± 13.353 |
| nary_matmul_chain_64 | **0.030 ± 0.001** | 0.035 ± 0.002 | 0.046 ± 0.009 | 0.079 ± 0.004 | 0.090 ± 0.025 |
| str_matrix_chain_multiplication_100 | **4.006 ± 0.062** | 5.446 ± 0.119 | 6.911 ± 0.236 | 10.564 ± 0.775 | 10.062 ± 1.388 |
| str_mps_varying_inner_product_200 | **8.942 ± 0.120** | 11.533 ± 0.397 | 15.608 ± 0.450 | 20.212 ± 0.335 | 20.915 ± 1.652 |
| str_nw_mera_closed_120 | **355.053 ± 11.743** | 398.968 ± 12.475 | 780.315 ± 14.711 | 776.459 ± 34.465 | 911.253 ± 43.275 |
| str_nw_mera_open_26 | **342.316 ± 8.273** | 444.481 ± 26.013 | 472.179 ± 17.062 | 647.555 ± 14.376 | 1027.524 ± 31.229 |
| tensornetwork_permutation_focus_step409_316 | **129.402 ± 2.876** | 152.600 ± 1.703 | 278.455 ± 9.624 | 351.282 ± 17.426 | 441.028 ± 47.675 |
| tensornetwork_permutation_light_415 | 144.348 ± 1.299 | **107.614 ± 1.169** | 277.240 ± 10.272 | 357.533 ± 16.299 | 442.068 ± 35.838 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.014 ± 0.012 | **0.767 ± 0.021** | 2.130 ± 2.868 | 2.028 ± 0.453 | 9.311 ± 6.371 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.221 ± 0.014 | **0.169 ± 0.010** | 0.241 ± 0.024 | 0.465 ± 0.047 | 0.448 ± 0.383 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.237 ± 0.010 | 0.223 ± 0.011 | **0.070 ± 0.007** | 0.288 ± 0.058 | 0.587 ± 0.296 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.202 ± 0.021 | 0.222 ± 0.007 | **0.067 ± 0.003** | 0.288 ± 0.020 | 4.850 ± 3.597 |
| bin_elementwise_mul_2048x2048 | **0.738 ± 0.042** | 0.815 ± 0.027 | 4.718 ± 0.288 | 8.667 ± 0.253 | 15.609 ± 0.576 |
| bin_elementwise_mul_512x512 | 0.055 ± 0.003 | **0.053 ± 0.003** | 0.055 ± 0.017 | 0.200 ± 0.088 | 0.093 ± 0.665 |
| bin_matmul_1024 | 12.826 ± 0.204 | **10.804 ± 0.106** | 28.919 ± 0.409 | 21.038 ± 0.446 | 35.550 ± 8.684 |
| bin_matmul_256 | 0.214 ± 0.014 | **0.165 ± 0.007** | 0.654 ± 0.039 | 0.471 ± 0.029 | 0.473 ± 0.037 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.009 ± 0.000 | **0.006 ± 0.000** | 0.023 ± 0.002 | 0.088 ± 0.017 | 0.009 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.027 ± 0.000** | 0.028 ± 0.001 | 0.109 ± 0.005 | 0.151 ± 0.033 | 0.055 ± 0.015 |
| bin_omeinsum_matmul_10x10 | 0.022 ± 0.001 | **0.016 ± 0.000** | 0.022 ± 0.006 | 0.073 ± 0.009 | **0.016 ± 0.001** |
| bin_outer_product_4096 | 16.754 ± 0.388 | 16.520 ± 0.453 | **14.625 ± 0.191** | 24.901 ± 1.148 | 226.915 ± 36.634 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 10.696 ± 0.097 | **9.959 ± 0.126** | 25.586 ± 0.380 | 22.671 ± 0.730 | 29.724 ± 11.485 |
| gm_queen5_5_3.wcsp | **652.364 ± 28.506** | 766.481 ± 29.583 | 1000.510 ± 20.560 | 1202.919 ± 37.226 | 2711.921 ± 112.579 |
| lm_batch_likelihood_brackets_4_4d | **9.764 ± 0.386** | 12.927 ± 7.733 | 11.316 ± 0.159 | 16.161 ± 0.554 | 27.032 ± 2.820 |
| lm_batch_likelihood_sentence_3_12d | **17.948 ± 0.894** | 39.019 ± 0.866 | 27.361 ± 0.457 | 33.742 ± 3.316 | 72.718 ± 41.795 |
| lm_batch_likelihood_sentence_4_4d | **9.203 ± 0.149** | 13.322 ± 0.606 | 12.246 ± 0.327 | 16.966 ± 1.011 | 37.825 ± 16.310 |
| nary_matmul_chain_64 | **0.030 ± 0.001** | 0.035 ± 0.002 | 0.046 ± 0.009 | 0.079 ± 0.004 | 0.090 ± 0.025 |
| str_matrix_chain_multiplication_100 | **4.451 ± 1.283** | 5.823 ± 0.303 | 6.896 ± 0.121 | 10.552 ± 0.672 | 9.722 ± 1.667 |
| str_mps_varying_inner_product_200 | **12.438 ± 0.309** | 12.749 ± 0.295 | 15.401 ± 0.158 | 19.724 ± 2.077 | 18.609 ± 2.383 |
| str_nw_mera_closed_120 | 394.768 ± 8.948 | **350.029 ± 11.407** | 622.334 ± 8.553 | 605.836 ± 38.124 | 753.823 ± 120.283 |
| str_nw_mera_open_26 | **349.855 ± 5.150** | 436.743 ± 10.607 | 486.915 ± 9.153 | 665.484 ± 23.232 | 1033.771 ± 37.606 |
| tensornetwork_permutation_focus_step409_316 | **129.402 ± 2.876** | 152.600 ± 1.703 | 278.455 ± 9.624 | 351.282 ± 17.426 | 441.028 ± 47.675 |
| tensornetwork_permutation_light_415 | 144.348 ± 1.299 | **107.614 ± 1.169** | 277.240 ± 10.272 | 357.533 ± 16.299 | 442.068 ± 35.838 |
