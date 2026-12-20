# CPU Einsum Benchmark Results

- Target profile: `mac-cpu`
- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`
- Benchmark commit: `1f535e1fbaf9c29d77b73435cefd6fab66887ddc`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/mac-cpu/cpu/einsum/20261220_172548/report.md`.


- Suite: `cpu/einsum`
- Target profile: `mac-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/mac-cpu/cpu/einsum/20261220_172548/run.yaml`
- Timestamp: `2026-12-20T17:25:48.963158+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one suite run under `data/results/mac-cpu/cpu/einsum/20261220_172548`.

- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

### CPU Information

- Model: `Apple M1 (Virtual)`
- Vendor: `Apple`
- Logical CPUs: `3`
- Physical CPUs: `3`
- Sockets: `1`
- Cores per socket: `3`
- Threads per core: `1`
- NUMA nodes: `1`
- Performance levels: `Standard: 3 physical / 3 logical (L1i 192 KiB, L1d 128 KiB, L2 12 MiB, 3 CPUs/L2)`
- Python platform: `macOS-26.7.3-arm64-arm-64bit-Mach-O`
- Container: `none`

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

- PyTorch: BLAS provider `accelerate`, version `2.12.0`, BLAS_INFO `accelerate`, LAPACK_INFO `accelerate`
  - linked BLAS/LAPACK libs: `/System/Library/Frameworks/Accelerate.framework/Versions/A/Accelerate`; `@rpath/libomp.dylib`
- JAX: dot backend `xla_cpu`, version `0.10.1`, jaxlib `0.10.1`, default backend `cpu`, LAPACK provider `internal_lapack`
  - linked LAPACK libs: `bazel-out/darwin_arm64-opt/bin/jaxlib/cpu/_lapack.so`

### Julia / OMEinsum.jl Backend

- Julia: version `1.13.5`, OMEinsum.jl `0.9.4`, BLAS provider `LBTConfig([ILP64] libopenblas64_.0.3.30.dylib)`, probe threads `1`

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

- `data/results/mac-cpu/cpu/einsum/20261220_172548/jax_cpu_t1_20261220_172548.log`
- `data/results/mac-cpu/cpu/einsum/20261220_172548/julia_omeinsum_t1_20261220_172548.log`
- `data/results/mac-cpu/cpu/einsum/20261220_172548/pytorch_cpu_t1_20261220_172548.log`
- `data/results/mac-cpu/cpu/einsum/20261220_172548/tenferro_eager_t1_20261220_172548.log`
- `data/results/mac-cpu/cpu/einsum/20261220_172548/tenferro_trace_t1_20261220_172548.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 3.638 ± 0.716 | 3.610 ± 0.569 | **0.763 ± 0.166** | 3.824 ± 0.182 | 10.392 ± 5.300 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.463 ± 0.016 | 0.483 ± 0.032 | **0.124 ± 0.001** | 0.570 ± 0.010 | 3.114 ± 3.987 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.227 ± 0.003 | 0.243 ± 0.028 | **0.211 ± 0.013** | 0.387 ± 0.015 | 0.905 ± 0.320 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.879 ± 0.025 | 0.266 ± 0.030 | **0.208 ± 0.013** | 0.524 ± 0.085 | 1.812 ± 7.012 |
| bin_elementwise_mul_2048x2048 | **2.145 ± 0.176** | 3.416 ± 0.328 | 2.277 ± 0.223 | 3.118 ± 0.223 | 4.047 ± 1.310 |
| bin_elementwise_mul_512x512 | 0.087 ± 0.015 | **0.079 ± 0.024** | 0.112 ± 0.006 | 0.333 ± 0.059 | 0.241 ± 0.271 |
| bin_matmul_1024 | 60.740 ± 11.873 | 51.778 ± 1.908 | **15.245 ± 4.660** | 50.396 ± 3.470 | 60.327 ± 9.691 |
| bin_matmul_256 | 1.003 ± 0.123 | 0.883 ± 0.107 | **0.136 ± 0.009** | 0.871 ± 0.015 | 1.099 ± 0.337 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.008 ± 0.011 | **0.004 ± 0.000** | 0.020 ± 0.004 | 0.083 ± 0.007 | 0.010 ± 0.002 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.026 ± 0.013 | **0.021 ± 0.003** | 0.204 ± 0.080 | 0.167 ± 0.052 | 0.085 ± 0.021 |
| bin_omeinsum_matmul_10x10 | 0.009 ± 0.001 | **0.007 ± 0.002** | 0.018 ± 0.003 | 0.071 ± 0.022 | 0.035 ± 0.070 |
| bin_outer_product_4096 | 4.828 ± 0.428 | 5.205 ± 0.398 | 3.603 ± 0.408 | **2.716 ± 0.323** | 219.738 ± 21.323 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 106.120 ± 11.221 | 91.535 ± 4.121 | **12.454 ± 3.110** | 54.498 ± 2.988 | 74.571 ± 27.612 |
| gm_queen5_5_3.wcsp | 5332.780 ± 1053.014 | 5658.282 ± 924.691 | **4074.922 ± 183.368** | 5860.810 ± 1404.456 | 4120.197 ± 752.807 |
| lm_batch_likelihood_brackets_4_4d | 23.942 ± 1.294 | 30.394 ± 6.818 | 14.958 ± 1.764 | **13.100 ± 0.747** | 30.890 ± 40.512 |
| lm_batch_likelihood_sentence_3_12d | 87.130 ± 18.889 | 89.329 ± 5.220 | **28.698 ± 3.203** | 52.642 ± 2.931 | 84.262 ± 30.866 |
| lm_batch_likelihood_sentence_4_4d | 34.774 ± 5.885 | 29.883 ± 2.842 | 17.768 ± 2.202 | **13.862 ± 0.643** | 25.900 ± 27.104 |
| nary_matmul_chain_64 | 0.036 ± 0.000 | 0.033 ± 0.063 | **0.026 ± 0.002** | 0.126 ± 0.010 | 0.190 ± 0.120 |
| str_matrix_chain_multiplication_100 | 17.183 ± 6.176 | 12.735 ± 0.706 | **6.582 ± 0.783** | 13.472 ± 0.995 | 14.049 ± 1.450 |
| str_mps_varying_inner_product_200 | 19.845 ± 3.280 | 17.151 ± 0.978 | **8.575 ± 2.174** | 18.402 ± 0.634 | 18.720 ± 10.263 |
| str_nw_mera_closed_120 | 2425.697 ± 85.562 | 2039.735 ± 153.737 | **358.858 ± 14.655** | 1512.383 ± 59.017 | 1334.976 ± 145.180 |
| str_nw_mera_open_26 | 1598.742 ± 95.834 | 1486.256 ± 132.702 | **239.303 ± 19.118** | 1137.213 ± 133.785 | 951.182 ± 50.714 |
| tensornetwork_permutation_focus_step409_316 | 281.772 ± 24.378 | 307.886 ± 23.271 | 263.225 ± 4.479 | 367.577 ± 21.832 | **232.482 ± 53.136** |
| tensornetwork_permutation_light_415 | 292.669 ± 30.602 | 260.895 ± 19.714 | 213.652 ± 5.809 | 372.044 ± 30.794 | **196.505 ± 3.505** |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 3.638 ± 0.716 | 3.610 ± 0.569 | **0.763 ± 0.166** | 3.824 ± 0.182 | 10.392 ± 5.300 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.463 ± 0.016 | 0.483 ± 0.032 | **0.124 ± 0.001** | 0.570 ± 0.010 | 3.114 ± 3.987 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.227 ± 0.003 | 0.243 ± 0.028 | **0.211 ± 0.013** | 0.387 ± 0.015 | 0.905 ± 0.320 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.879 ± 0.025 | 0.266 ± 0.030 | **0.208 ± 0.013** | 0.524 ± 0.085 | 1.812 ± 7.012 |
| bin_elementwise_mul_2048x2048 | **2.145 ± 0.176** | 3.416 ± 0.328 | 2.277 ± 0.223 | 3.118 ± 0.223 | 4.047 ± 1.310 |
| bin_elementwise_mul_512x512 | 0.087 ± 0.015 | **0.079 ± 0.024** | 0.112 ± 0.006 | 0.333 ± 0.059 | 0.241 ± 0.271 |
| bin_matmul_1024 | 60.740 ± 11.873 | 51.778 ± 1.908 | **15.245 ± 4.660** | 50.396 ± 3.470 | 60.327 ± 9.691 |
| bin_matmul_256 | 1.003 ± 0.123 | 0.883 ± 0.107 | **0.136 ± 0.009** | 0.871 ± 0.015 | 1.099 ± 0.337 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.008 ± 0.011 | **0.004 ± 0.000** | 0.020 ± 0.004 | 0.083 ± 0.007 | 0.010 ± 0.002 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.026 ± 0.013 | **0.021 ± 0.003** | 0.204 ± 0.080 | 0.167 ± 0.052 | 0.085 ± 0.021 |
| bin_omeinsum_matmul_10x10 | 0.009 ± 0.001 | **0.007 ± 0.002** | 0.018 ± 0.003 | 0.071 ± 0.022 | 0.035 ± 0.070 |
| bin_outer_product_4096 | 4.828 ± 0.428 | 5.205 ± 0.398 | 3.603 ± 0.408 | **2.716 ± 0.323** | 219.738 ± 21.323 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 106.120 ± 11.221 | 91.535 ± 4.121 | **12.454 ± 3.110** | 54.498 ± 2.988 | 74.571 ± 27.612 |
| gm_queen5_5_3.wcsp | 2148.457 ± 159.737 | 1509.618 ± 97.614 | **812.559 ± 85.778** | 1209.882 ± 64.838 | 1559.016 ± 907.800 |
| lm_batch_likelihood_brackets_4_4d | 47.910 ± 13.264 | 24.115 ± 0.698 | **14.448 ± 1.611** | 15.404 ± 1.854 | 22.997 ± 4.246 |
| lm_batch_likelihood_sentence_3_12d | 123.245 ± 35.569 | 92.516 ± 5.699 | **25.451 ± 2.127** | 55.099 ± 4.169 | 79.117 ± 26.973 |
| lm_batch_likelihood_sentence_4_4d | 32.949 ± 5.639 | 27.101 ± 1.381 | 14.727 ± 0.833 | **14.701 ± 2.044** | 21.663 ± 31.314 |
| nary_matmul_chain_64 | 0.036 ± 0.000 | 0.033 ± 0.063 | **0.026 ± 0.002** | 0.126 ± 0.010 | 0.190 ± 0.120 |
| str_matrix_chain_multiplication_100 | 15.712 ± 2.052 | 12.745 ± 0.746 | **5.417 ± 1.432** | 13.964 ± 1.851 | 15.254 ± 2.835 |
| str_mps_varying_inner_product_200 | 21.263 ± 3.299 | 20.239 ± 0.658 | **8.151 ± 0.485** | 21.964 ± 1.144 | 16.906 ± 7.211 |
| str_nw_mera_closed_120 | 2527.834 ± 174.639 | 1970.549 ± 93.149 | **270.289 ± 8.559** | 1563.339 ± 148.581 | 1309.318 ± 82.950 |
| str_nw_mera_open_26 | 1538.049 ± 158.529 | 1481.698 ± 56.555 | **237.922 ± 18.427** | 1212.819 ± 174.749 | 1037.397 ± 126.128 |
| tensornetwork_permutation_focus_step409_316 | 281.772 ± 24.378 | 307.886 ± 23.271 | 263.225 ± 4.479 | 367.577 ± 21.832 | **232.482 ± 53.136** |
| tensornetwork_permutation_light_415 | 292.669 ± 30.602 | 260.895 ± 19.714 | 213.652 ± 5.809 | 372.044 ± 30.794 | **196.505 ± 3.505** |

## Threads: 4

Source report: `data/results/mac-cpu/cpu/einsum/20261220_175925/report.md`.


- Suite: `cpu/einsum`
- Target profile: `mac-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/mac-cpu/cpu/einsum/20261220_175925/run.yaml`
- Timestamp: `2026-12-20T17:59:25.128825+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one suite run under `data/results/mac-cpu/cpu/einsum/20261220_175925`.

- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

### CPU Information

- Model: `Apple M1 (Virtual)`
- Vendor: `Apple`
- Logical CPUs: `3`
- Physical CPUs: `3`
- Sockets: `1`
- Cores per socket: `3`
- Threads per core: `1`
- NUMA nodes: `1`
- Performance levels: `Standard: 3 physical / 3 logical (L1i 192 KiB, L1d 128 KiB, L2 12 MiB, 3 CPUs/L2)`
- Python platform: `macOS-26.7.3-arm64-arm-64bit-Mach-O`
- Container: `none`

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

- PyTorch: BLAS provider `accelerate`, version `2.12.0`, BLAS_INFO `accelerate`, LAPACK_INFO `accelerate`
  - linked BLAS/LAPACK libs: `/System/Library/Frameworks/Accelerate.framework/Versions/A/Accelerate`; `@rpath/libomp.dylib`
- JAX: dot backend `xla_cpu`, version `0.10.1`, jaxlib `0.10.1`, default backend `cpu`, LAPACK provider `internal_lapack`
  - linked LAPACK libs: `bazel-out/darwin_arm64-opt/bin/jaxlib/cpu/_lapack.so`

### Julia / OMEinsum.jl Backend

- Julia: version `1.13.5`, OMEinsum.jl `0.9.4`, BLAS provider `LBTConfig([ILP64] libopenblas64_.0.3.30.dylib)`, probe threads `4`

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

- `data/results/mac-cpu/cpu/einsum/20261220_175925/jax_cpu_t4_20261220_175925.log`
- `data/results/mac-cpu/cpu/einsum/20261220_175925/julia_omeinsum_t4_20261220_175925.log`
- `data/results/mac-cpu/cpu/einsum/20261220_175925/pytorch_cpu_t4_20261220_175925.log`
- `data/results/mac-cpu/cpu/einsum/20261220_175925/tenferro_eager_t4_20261220_175925.log`
- `data/results/mac-cpu/cpu/einsum/20261220_175925/tenferro_trace_t4_20261220_175925.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 3.867 ± 1.153 | 2.641 ± 0.550 | **0.832 ± 0.185** | 2.516 ± 0.605 | 150.470 ± 77.641 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.621 ± 0.186 | 0.608 ± 0.137 | **0.152 ± 0.012** | 0.727 ± 0.130 | 1.057 ± 0.632 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.190 ± 0.041 | **0.179 ± 0.018** | 0.243 ± 0.091 | 0.525 ± 0.249 | 0.732 ± 0.370 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.248 ± 0.026 | **0.188 ± 0.027** | 0.294 ± 0.103 | 0.544 ± 0.130 | 1.288 ± 0.268 |
| bin_elementwise_mul_2048x2048 | **1.937 ± 0.863** | 2.667 ± 0.239 | 2.767 ± 0.353 | 3.310 ± 0.311 | 2.846 ± 0.689 |
| bin_elementwise_mul_512x512 | 0.105 ± 0.047 | **0.061 ± 0.017** | 0.198 ± 0.119 | 0.409 ± 0.159 | 0.080 ± 0.170 |
| bin_matmul_1024 | 22.425 ± 4.964 | 22.628 ± 14.176 | **13.001 ± 4.448** | 30.458 ± 15.516 | 39.973 ± 7.846 |
| bin_matmul_256 | 0.596 ± 0.226 | 0.648 ± 0.199 | **0.126 ± 0.001** | 1.182 ± 0.490 | 4.356 ± 0.966 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.006 ± 0.000 | **0.005 ± 0.000** | 0.018 ± 0.001 | 0.298 ± 0.054 | 0.009 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.033 ± 0.012** | 0.064 ± 0.040 | 0.074 ± 0.001 | 0.222 ± 0.281 | 0.065 ± 0.018 |
| bin_omeinsum_matmul_10x10 | 0.010 ± 0.002 | **0.008 ± 0.009** | 0.017 ± 0.001 | 0.290 ± 0.247 | 0.022 ± 0.005 |
| bin_outer_product_4096 | 3.465 ± 0.811 | 3.512 ± 0.830 | **2.927 ± 0.233** | 4.658 ± 2.864 | 242.277 ± 18.417 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 52.445 ± 14.653 | 44.918 ± 13.575 | **11.342 ± 1.093** | 28.998 ± 6.322 | 36.302 ± 10.280 |
| gm_queen5_5_3.wcsp | 2765.578 ± 806.751 | 2998.723 ± 427.648 | **1837.632 ± 132.016** | 2938.426 ± 277.230 | 6097.084 ± 609.679 |
| lm_batch_likelihood_brackets_4_4d | 18.866 ± 3.985 | 26.186 ± 3.151 | **18.111 ± 2.831** | 21.150 ± 3.669 | 112.393 ± 15.707 |
| lm_batch_likelihood_sentence_3_12d | 42.852 ± 15.127 | 59.634 ± 7.199 | **28.556 ± 3.171** | 38.453 ± 6.640 | 91.963 ± 25.291 |
| lm_batch_likelihood_sentence_4_4d | 25.530 ± 10.633 | 30.753 ± 5.261 | **17.931 ± 1.340** | 19.394 ± 5.208 | 86.270 ± 33.976 |
| nary_matmul_chain_64 | 0.095 ± 0.055 | 0.074 ± 0.011 | **0.024 ± 0.002** | 0.117 ± 0.123 | 0.110 ± 0.019 |
| str_matrix_chain_multiplication_100 | 13.504 ± 5.735 | 18.240 ± 2.639 | **5.740 ± 0.491** | 12.578 ± 3.653 | 286.303 ± 168.249 |
| str_mps_varying_inner_product_200 | 36.246 ± 9.430 | 39.724 ± 3.424 | **9.077 ± 1.679** | 24.057 ± 3.894 | 18.674 ± 4.892 |
| str_nw_mera_closed_120 | 1072.961 ± 58.254 | 1178.193 ± 46.183 | **358.271 ± 15.274** | 587.902 ± 88.703 | 832.165 ± 143.844 |
| str_nw_mera_open_26 | 623.161 ± 81.685 | 866.490 ± 50.079 | **254.958 ± 32.314** | 472.803 ± 31.532 | 946.961 ± 378.367 |
| tensornetwork_permutation_focus_step409_316 | **138.404 ± 26.512** | 181.191 ± 9.653 | 175.102 ± 22.672 | 249.602 ± 59.324 | 429.983 ± 92.970 |
| tensornetwork_permutation_light_415 | **121.087 ± 18.677** | 137.651 ± 7.073 | 144.948 ± 14.178 | 259.765 ± 33.839 | 399.781 ± 100.670 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 3.867 ± 1.153 | 2.641 ± 0.550 | **0.832 ± 0.185** | 2.516 ± 0.605 | 150.470 ± 77.641 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.621 ± 0.186 | 0.608 ± 0.137 | **0.152 ± 0.012** | 0.727 ± 0.130 | 1.057 ± 0.632 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.190 ± 0.041 | **0.179 ± 0.018** | 0.243 ± 0.091 | 0.525 ± 0.249 | 0.732 ± 0.370 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.248 ± 0.026 | **0.188 ± 0.027** | 0.294 ± 0.103 | 0.544 ± 0.130 | 1.288 ± 0.268 |
| bin_elementwise_mul_2048x2048 | **1.937 ± 0.863** | 2.667 ± 0.239 | 2.767 ± 0.353 | 3.310 ± 0.311 | 2.846 ± 0.689 |
| bin_elementwise_mul_512x512 | 0.105 ± 0.047 | **0.061 ± 0.017** | 0.198 ± 0.119 | 0.409 ± 0.159 | 0.080 ± 0.170 |
| bin_matmul_1024 | 22.425 ± 4.964 | 22.628 ± 14.176 | **13.001 ± 4.448** | 30.458 ± 15.516 | 39.973 ± 7.846 |
| bin_matmul_256 | 0.596 ± 0.226 | 0.648 ± 0.199 | **0.126 ± 0.001** | 1.182 ± 0.490 | 4.356 ± 0.966 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.006 ± 0.000 | **0.005 ± 0.000** | 0.018 ± 0.001 | 0.298 ± 0.054 | 0.009 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.033 ± 0.012** | 0.064 ± 0.040 | 0.074 ± 0.001 | 0.222 ± 0.281 | 0.065 ± 0.018 |
| bin_omeinsum_matmul_10x10 | 0.010 ± 0.002 | **0.008 ± 0.009** | 0.017 ± 0.001 | 0.290 ± 0.247 | 0.022 ± 0.005 |
| bin_outer_product_4096 | 3.465 ± 0.811 | 3.512 ± 0.830 | **2.927 ± 0.233** | 4.658 ± 2.864 | 242.277 ± 18.417 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 52.445 ± 14.653 | 44.918 ± 13.575 | **11.342 ± 1.093** | 28.998 ± 6.322 | 36.302 ± 10.280 |
| gm_queen5_5_3.wcsp | 1000.942 ± 172.897 | 983.477 ± 159.330 | **606.992 ± 73.305** | 787.812 ± 104.957 | 1250.123 ± 825.057 |
| lm_batch_likelihood_brackets_4_4d | **16.940 ± 1.904** | 24.255 ± 4.616 | 18.233 ± 4.943 | 21.497 ± 1.143 | 92.281 ± 15.640 |
| lm_batch_likelihood_sentence_3_12d | 41.888 ± 2.776 | 61.334 ± 7.291 | **29.844 ± 6.255** | 39.202 ± 7.853 | 107.922 ± 38.295 |
| lm_batch_likelihood_sentence_4_4d | **16.355 ± 1.598** | 28.593 ± 6.893 | 19.324 ± 2.277 | 23.447 ± 4.343 | 138.551 ± 31.415 |
| nary_matmul_chain_64 | 0.095 ± 0.055 | 0.074 ± 0.011 | **0.024 ± 0.002** | 0.117 ± 0.123 | 0.110 ± 0.019 |
| str_matrix_chain_multiplication_100 | 9.579 ± 0.953 | 14.565 ± 3.420 | **5.200 ± 0.448** | 18.844 ± 5.337 | 256.818 ± 32.912 |
| str_mps_varying_inner_product_200 | 29.493 ± 4.604 | 34.392 ± 8.781 | **12.686 ± 2.804** | 28.982 ± 1.743 | 15.372 ± 24.752 |
| str_nw_mera_closed_120 | 1047.429 ± 119.689 | 1153.392 ± 70.545 | **320.159 ± 27.090** | 542.061 ± 26.210 | 947.296 ± 252.342 |
| str_nw_mera_open_26 | 665.013 ± 75.304 | 861.493 ± 95.620 | **242.205 ± 9.516** | 499.313 ± 76.321 | 1074.192 ± 194.157 |
| tensornetwork_permutation_focus_step409_316 | **138.404 ± 26.512** | 181.191 ± 9.653 | 175.102 ± 22.672 | 249.602 ± 59.324 | 429.983 ± 92.970 |
| tensornetwork_permutation_light_415 | **121.087 ± 18.677** | 137.651 ± 7.073 | 144.948 ± 14.178 | 259.765 ± 33.839 | 399.781 ± 100.670 |
