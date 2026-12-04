# CPU Einsum Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`
- Benchmark commit: `3e10e039f274541ecf69c4cc580ed3bf481ab2a3`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261204_175219/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261204_175219/run.yaml`
- Timestamp: `2026-12-04T17:52:19.865440+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261204_175219`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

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

- `data/results/amd-cpu/cpu/einsum/20261204_175219/jax_cpu_t1_20261204_175219.log`
- `data/results/amd-cpu/cpu/einsum/20261204_175219/julia_omeinsum_t1_20261204_175219.log`
- `data/results/amd-cpu/cpu/einsum/20261204_175219/pytorch_cpu_t1_20261204_175219.log`
- `data/results/amd-cpu/cpu/einsum/20261204_175219/tenferro_eager_t1_20261204_175219.log`
- `data/results/amd-cpu/cpu/einsum/20261204_175219/tenferro_trace_t1_20261204_175219.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.900 ± 0.075 | **1.234 ± 0.044** | 3.549 ± 0.095 | 3.188 ± 0.065 | 7.040 ± 4.260 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.257 ± 0.013 | **0.161 ± 0.001** | 0.462 ± 0.032 | 0.509 ± 0.049 | 0.574 ± 1.118 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.530 ± 0.011 | 0.512 ± 0.007 | **0.100 ± 0.016** | 0.301 ± 0.069 | 2.746 ± 2.973 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 1.423 ± 0.025 | 0.507 ± 0.016 | **0.098 ± 0.003** | 0.298 ± 0.030 | 5.294 ± 4.986 |
| bin_elementwise_mul_2048x2048 | 1.782 ± 0.132 | **1.544 ± 0.048** | 13.184 ± 0.199 | 15.711 ± 0.727 | 16.770 ± 6.094 |
| bin_elementwise_mul_512x512 | 0.073 ± 0.007 | **0.063 ± 0.004** | 0.082 ± 0.003 | 0.176 ± 0.016 | 0.125 ± 0.698 |
| bin_matmul_1024 | 30.224 ± 0.719 | **19.731 ± 0.272** | 48.973 ± 1.210 | 42.212 ± 0.842 | 48.260 ± 6.527 |
| bin_matmul_256 | 0.357 ± 0.014 | **0.304 ± 0.014** | 0.993 ± 0.008 | 0.744 ± 0.029 | 1.342 ± 0.761 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.006 ± 0.000 | **0.004 ± 0.000** | 0.023 ± 0.009 | 0.090 ± 0.010 | 0.010 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.016 ± 0.000** | 0.017 ± 0.001 | 0.075 ± 0.001 | 0.129 ± 0.018 | 0.057 ± 0.030 |
| bin_omeinsum_matmul_10x10 | 0.010 ± 0.000 | **0.005 ± 0.000** | 0.015 ± 0.000 | 0.057 ± 0.013 | 0.016 ± 0.003 |
| bin_outer_product_4096 | 51.014 ± 1.113 | 50.580 ± 0.540 | **45.569 ± 0.531** | 51.180 ± 0.786 | 246.000 ± 79.225 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 22.738 ± 0.460 | **21.159 ± 0.284** | 50.084 ± 1.028 | 45.527 ± 0.470 | 38.082 ± 7.237 |
| gm_queen5_5_3.wcsp | 5484.123 ± 224.636 | 4911.492 ± 220.074 | 6054.660 ± 260.912 | **4858.178 ± 181.805** | 8381.758 ± 250.665 |
| lm_batch_likelihood_brackets_4_4d | 17.376 ± 0.304 | 22.523 ± 0.530 | 20.436 ± 0.307 | **11.338 ± 0.380** | 31.122 ± 39.075 |
| lm_batch_likelihood_sentence_3_12d | **33.583 ± 0.466** | 86.684 ± 2.324 | 52.481 ± 2.150 | 76.937 ± 1.831 | 53.219 ± 11.869 |
| lm_batch_likelihood_sentence_4_4d | 19.130 ± 0.386 | 24.715 ± 0.457 | 22.834 ± 0.669 | **11.977 ± 0.493** | 19.441 ± 1.543 |
| nary_matmul_chain_64 | 0.019 ± 0.001 | **0.015 ± 0.000** | 0.042 ± 0.011 | 0.090 ± 0.007 | 0.040 ± 0.007 |
| str_matrix_chain_multiplication_100 | **5.127 ± 0.080** | 5.734 ± 0.047 | 11.909 ± 0.158 | 11.781 ± 1.789 | 11.984 ± 0.885 |
| str_mps_varying_inner_product_200 | **9.397 ± 0.083** | 11.536 ± 0.552 | 17.643 ± 0.561 | 17.245 ± 0.141 | 21.112 ± 1.877 |
| str_nw_mera_closed_120 | **724.124 ± 27.884** | 757.494 ± 25.249 | 1642.310 ± 56.766 | 1728.757 ± 32.428 | 1319.265 ± 33.516 |
| str_nw_mera_open_26 | **622.550 ± 18.224** | 895.767 ± 22.040 | 1039.777 ± 14.838 | 1445.213 ± 21.272 | 1304.555 ± 67.935 |
| tensornetwork_permutation_focus_step409_316 | **225.280 ± 5.046** | 331.648 ± 17.438 | 698.830 ± 11.379 | 920.933 ± 438.846 | 465.810 ± 60.121 |
| tensornetwork_permutation_light_415 | **215.331 ± 3.106** | 256.841 ± 6.033 | 676.381 ± 19.990 | 875.917 ± 482.941 | 468.839 ± 21.931 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.900 ± 0.075 | **1.234 ± 0.044** | 3.549 ± 0.095 | 3.188 ± 0.065 | 7.040 ± 4.260 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.257 ± 0.013 | **0.161 ± 0.001** | 0.462 ± 0.032 | 0.509 ± 0.049 | 0.574 ± 1.118 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.530 ± 0.011 | 0.512 ± 0.007 | **0.100 ± 0.016** | 0.301 ± 0.069 | 2.746 ± 2.973 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 1.423 ± 0.025 | 0.507 ± 0.016 | **0.098 ± 0.003** | 0.298 ± 0.030 | 5.294 ± 4.986 |
| bin_elementwise_mul_2048x2048 | 1.782 ± 0.132 | **1.544 ± 0.048** | 13.184 ± 0.199 | 15.711 ± 0.727 | 16.770 ± 6.094 |
| bin_elementwise_mul_512x512 | 0.073 ± 0.007 | **0.063 ± 0.004** | 0.082 ± 0.003 | 0.176 ± 0.016 | 0.125 ± 0.698 |
| bin_matmul_1024 | 30.224 ± 0.719 | **19.731 ± 0.272** | 48.973 ± 1.210 | 42.212 ± 0.842 | 48.260 ± 6.527 |
| bin_matmul_256 | 0.357 ± 0.014 | **0.304 ± 0.014** | 0.993 ± 0.008 | 0.744 ± 0.029 | 1.342 ± 0.761 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.006 ± 0.000 | **0.004 ± 0.000** | 0.023 ± 0.009 | 0.090 ± 0.010 | 0.010 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.016 ± 0.000** | 0.017 ± 0.001 | 0.075 ± 0.001 | 0.129 ± 0.018 | 0.057 ± 0.030 |
| bin_omeinsum_matmul_10x10 | 0.010 ± 0.000 | **0.005 ± 0.000** | 0.015 ± 0.000 | 0.057 ± 0.013 | 0.016 ± 0.003 |
| bin_outer_product_4096 | 51.014 ± 1.113 | 50.580 ± 0.540 | **45.569 ± 0.531** | 51.180 ± 0.786 | 246.000 ± 79.225 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 22.738 ± 0.460 | **21.159 ± 0.284** | 50.084 ± 1.028 | 45.527 ± 0.470 | 38.082 ± 7.237 |
| gm_queen5_5_3.wcsp | **1438.490 ± 34.847** | 1660.029 ± 59.911 | 2393.925 ± 312.143 | 1819.043 ± 49.367 | 2914.963 ± 73.145 |
| lm_batch_likelihood_brackets_4_4d | 16.041 ± 1.526 | 19.940 ± 0.335 | 25.027 ± 0.504 | **11.900 ± 0.494** | 21.268 ± 11.213 |
| lm_batch_likelihood_sentence_3_12d | **37.391 ± 1.654** | 73.885 ± 1.352 | 57.047 ± 0.554 | 56.029 ± 1.393 | 67.012 ± 45.106 |
| lm_batch_likelihood_sentence_4_4d | 16.291 ± 1.305 | 21.935 ± 0.503 | 26.292 ± 0.631 | **11.976 ± 0.228** | 20.239 ± 9.770 |
| nary_matmul_chain_64 | 0.019 ± 0.001 | **0.015 ± 0.000** | 0.042 ± 0.011 | 0.090 ± 0.007 | 0.040 ± 0.007 |
| str_matrix_chain_multiplication_100 | **4.827 ± 0.081** | 5.599 ± 0.101 | 12.342 ± 0.255 | 11.068 ± 0.103 | 11.949 ± 0.719 |
| str_mps_varying_inner_product_200 | **9.749 ± 0.274** | 12.448 ± 0.615 | 15.992 ± 0.283 | 17.010 ± 0.359 | 19.621 ± 5.048 |
| str_nw_mera_closed_120 | 677.398 ± 6.870 | **635.603 ± 21.053** | 1312.462 ± 34.260 | 1396.327 ± 31.685 | 1079.706 ± 42.796 |
| str_nw_mera_open_26 | **619.801 ± 14.656** | 923.027 ± 15.571 | 1052.896 ± 18.446 | 1486.330 ± 19.333 | 1276.811 ± 44.179 |
| tensornetwork_permutation_focus_step409_316 | **225.280 ± 5.046** | 331.648 ± 17.438 | 698.830 ± 11.379 | 920.933 ± 438.846 | 465.810 ± 60.121 |
| tensornetwork_permutation_light_415 | **215.331 ± 3.106** | 256.841 ± 6.033 | 676.381 ± 19.990 | 875.917 ± 482.941 | 468.839 ± 21.931 |

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261204_182456/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261204_182456/run.yaml`
- Timestamp: `2026-12-04T18:24:56.625402+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261204_182456`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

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

- `data/results/amd-cpu/cpu/einsum/20261204_182456/jax_cpu_t4_20261204_182456.log`
- `data/results/amd-cpu/cpu/einsum/20261204_182456/julia_omeinsum_t4_20261204_182456.log`
- `data/results/amd-cpu/cpu/einsum/20261204_182456/pytorch_cpu_t4_20261204_182456.log`
- `data/results/amd-cpu/cpu/einsum/20261204_182456/tenferro_eager_t4_20261204_182456.log`
- `data/results/amd-cpu/cpu/einsum/20261204_182456/tenferro_trace_t4_20261204_182456.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.041 ± 0.014 | **0.788 ± 0.016** | 1.701 ± 1.953 | 1.796 ± 0.539 | 6.856 ± 3.412 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.224 ± 0.003 | **0.168 ± 0.005** | 0.244 ± 0.008 | 0.482 ± 0.013 | 0.464 ± 0.203 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.238 ± 0.010 | 0.238 ± 0.032 | **0.072 ± 0.003** | 0.237 ± 0.021 | 0.395 ± 2.948 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.203 ± 0.010 | 0.234 ± 0.003 | **0.071 ± 0.006** | 0.232 ± 0.024 | 5.047 ± 5.528 |
| bin_elementwise_mul_2048x2048 | **0.649 ± 0.026** | 0.697 ± 0.057 | 4.617 ± 0.637 | 8.674 ± 1.088 | 16.161 ± 0.929 |
| bin_elementwise_mul_512x512 | **0.057 ± 0.003** | 0.063 ± 0.005 | **0.057 ± 0.003** | 0.195 ± 0.029 | 0.108 ± 0.722 |
| bin_matmul_1024 | 14.059 ± 0.187 | **11.454 ± 0.223** | 29.427 ± 0.562 | 21.260 ± 0.621 | 38.504 ± 10.660 |
| bin_matmul_256 | 0.219 ± 0.014 | **0.177 ± 0.006** | 0.641 ± 0.037 | 0.492 ± 0.031 | 0.542 ± 0.028 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.009 ± 0.000 | **0.006 ± 0.000** | 0.022 ± 0.002 | 0.090 ± 0.011 | 0.009 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.027 ± 0.000** | 0.029 ± 0.001 | 0.109 ± 0.010 | 0.134 ± 0.021 | 0.034 ± 0.011 |
| bin_omeinsum_matmul_10x10 | 0.022 ± 0.001 | **0.016 ± 0.000** | 0.022 ± 0.001 | 0.058 ± 0.010 | 0.017 ± 0.001 |
| bin_outer_product_4096 | 16.276 ± 0.505 | 16.103 ± 0.523 | **15.008 ± 0.570** | 25.244 ± 0.515 | 244.333 ± 45.874 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 10.974 ± 0.755 | **10.280 ± 0.251** | 24.540 ± 0.519 | 22.726 ± 1.232 | 26.289 ± 12.561 |
| gm_queen5_5_3.wcsp | 2689.287 ± 77.571 | 2805.693 ± 143.098 | **2603.438 ± 44.608** | 3085.883 ± 52.719 | 8053.837 ± 154.589 |
| lm_batch_likelihood_brackets_4_4d | **9.059 ± 0.661** | 13.832 ± 0.163 | 10.559 ± 0.247 | 16.838 ± 0.430 | 26.360 ± 15.719 |
| lm_batch_likelihood_sentence_3_12d | **14.488 ± 0.621** | 36.824 ± 1.371 | 50.779 ± 1.229 | 37.184 ± 6.603 | 53.457 ± 13.602 |
| lm_batch_likelihood_sentence_4_4d | **10.122 ± 0.290** | 13.716 ± 0.300 | 11.672 ± 0.706 | 16.575 ± 0.983 | 26.706 ± 12.546 |
| nary_matmul_chain_64 | **0.032 ± 0.001** | 0.035 ± 0.003 | 0.047 ± 0.000 | 0.111 ± 0.005 | 0.083 ± 0.035 |
| str_matrix_chain_multiplication_100 | **3.626 ± 0.163** | 5.010 ± 0.148 | 7.153 ± 0.093 | 10.649 ± 0.355 | 13.950 ± 8.385 |
| str_mps_varying_inner_product_200 | **8.408 ± 0.344** | 11.057 ± 0.193 | 16.426 ± 0.682 | 20.203 ± 0.436 | 20.001 ± 1.658 |
| str_nw_mera_closed_120 | **370.392 ± 6.885** | 404.552 ± 19.358 | 792.215 ± 16.423 | 806.979 ± 37.790 | 921.523 ± 42.269 |
| str_nw_mera_open_26 | **365.557 ± 7.292** | 455.739 ± 9.115 | 496.934 ± 16.031 | 670.916 ± 30.214 | 1037.180 ± 29.473 |
| tensornetwork_permutation_focus_step409_316 | **133.907 ± 2.276** | 162.716 ± 2.494 | 294.871 ± 11.962 | 356.527 ± 15.951 | 442.790 ± 44.090 |
| tensornetwork_permutation_light_415 | 148.007 ± 3.374 | **115.096 ± 3.626** | 291.651 ± 12.577 | 361.957 ± 20.286 | 434.510 ± 45.520 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.041 ± 0.014 | **0.788 ± 0.016** | 1.701 ± 1.953 | 1.796 ± 0.539 | 6.856 ± 3.412 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.224 ± 0.003 | **0.168 ± 0.005** | 0.244 ± 0.008 | 0.482 ± 0.013 | 0.464 ± 0.203 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.238 ± 0.010 | 0.238 ± 0.032 | **0.072 ± 0.003** | 0.237 ± 0.021 | 0.395 ± 2.948 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.203 ± 0.010 | 0.234 ± 0.003 | **0.071 ± 0.006** | 0.232 ± 0.024 | 5.047 ± 5.528 |
| bin_elementwise_mul_2048x2048 | **0.649 ± 0.026** | 0.697 ± 0.057 | 4.617 ± 0.637 | 8.674 ± 1.088 | 16.161 ± 0.929 |
| bin_elementwise_mul_512x512 | **0.057 ± 0.003** | 0.063 ± 0.005 | **0.057 ± 0.003** | 0.195 ± 0.029 | 0.108 ± 0.722 |
| bin_matmul_1024 | 14.059 ± 0.187 | **11.454 ± 0.223** | 29.427 ± 0.562 | 21.260 ± 0.621 | 38.504 ± 10.660 |
| bin_matmul_256 | 0.219 ± 0.014 | **0.177 ± 0.006** | 0.641 ± 0.037 | 0.492 ± 0.031 | 0.542 ± 0.028 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.009 ± 0.000 | **0.006 ± 0.000** | 0.022 ± 0.002 | 0.090 ± 0.011 | 0.009 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.027 ± 0.000** | 0.029 ± 0.001 | 0.109 ± 0.010 | 0.134 ± 0.021 | 0.034 ± 0.011 |
| bin_omeinsum_matmul_10x10 | 0.022 ± 0.001 | **0.016 ± 0.000** | 0.022 ± 0.001 | 0.058 ± 0.010 | 0.017 ± 0.001 |
| bin_outer_product_4096 | 16.276 ± 0.505 | 16.103 ± 0.523 | **15.008 ± 0.570** | 25.244 ± 0.515 | 244.333 ± 45.874 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 10.974 ± 0.755 | **10.280 ± 0.251** | 24.540 ± 0.519 | 22.726 ± 1.232 | 26.289 ± 12.561 |
| gm_queen5_5_3.wcsp | **699.773 ± 14.577** | 783.927 ± 26.692 | 1033.062 ± 16.348 | 1246.189 ± 40.932 | 2833.751 ± 48.815 |
| lm_batch_likelihood_brackets_4_4d | **9.387 ± 0.242** | 12.913 ± 0.545 | 11.287 ± 0.180 | 17.519 ± 0.859 | 28.132 ± 16.250 |
| lm_batch_likelihood_sentence_3_12d | **17.884 ± 0.945** | 43.287 ± 1.121 | 27.203 ± 0.440 | 40.791 ± 4.054 | 65.688 ± 33.297 |
| lm_batch_likelihood_sentence_4_4d | **9.478 ± 0.185** | 13.689 ± 0.319 | 11.938 ± 0.633 | 17.138 ± 0.869 | 34.456 ± 20.008 |
| nary_matmul_chain_64 | **0.032 ± 0.001** | 0.035 ± 0.003 | 0.047 ± 0.000 | 0.111 ± 0.005 | 0.083 ± 0.035 |
| str_matrix_chain_multiplication_100 | **4.348 ± 0.075** | 5.467 ± 0.161 | 7.104 ± 0.090 | 10.811 ± 0.691 | 11.120 ± 1.663 |
| str_mps_varying_inner_product_200 | **10.783 ± 0.343** | 12.401 ± 0.481 | 16.187 ± 0.170 | 20.627 ± 0.608 | 19.806 ± 2.251 |
| str_nw_mera_closed_120 | 397.866 ± 5.124 | **357.431 ± 16.434** | 662.143 ± 18.480 | 666.570 ± 34.418 | 769.407 ± 156.367 |
| str_nw_mera_open_26 | **348.936 ± 16.365** | 452.939 ± 13.971 | 503.006 ± 10.222 | 731.688 ± 34.659 | 1035.986 ± 65.217 |
| tensornetwork_permutation_focus_step409_316 | **133.907 ± 2.276** | 162.716 ± 2.494 | 294.871 ± 11.962 | 356.527 ± 15.951 | 442.790 ± 44.090 |
| tensornetwork_permutation_light_415 | 148.007 ± 3.374 | **115.096 ± 3.626** | 291.651 ± 12.577 | 361.957 ± 20.286 | 434.510 ± 45.520 |
