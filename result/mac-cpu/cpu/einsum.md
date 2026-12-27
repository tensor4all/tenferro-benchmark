# CPU Einsum Benchmark Results

- Target profile: `mac-cpu`
- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`
- Benchmark commit: `b209ae155cfd415b2b0c69c17f67ece24b51fc35`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/mac-cpu/cpu/einsum/20261227_172237/report.md`.


- Suite: `cpu/einsum`
- Target profile: `mac-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/mac-cpu/cpu/einsum/20261227_172237/run.yaml`
- Timestamp: `2026-12-27T17:22:37.797451+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one suite run under `data/results/mac-cpu/cpu/einsum/20261227_172237`.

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

- `data/results/mac-cpu/cpu/einsum/20261227_172237/jax_cpu_t1_20261227_172237.log`
- `data/results/mac-cpu/cpu/einsum/20261227_172237/julia_omeinsum_t1_20261227_172237.log`
- `data/results/mac-cpu/cpu/einsum/20261227_172237/pytorch_cpu_t1_20261227_172237.log`
- `data/results/mac-cpu/cpu/einsum/20261227_172237/tenferro_eager_t1_20261227_172237.log`
- `data/results/mac-cpu/cpu/einsum/20261227_172237/tenferro_trace_t1_20261227_172237.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 3.576 ± 0.283 | 3.490 ± 0.045 | **0.777 ± 0.037** | 3.996 ± 0.129 | 4.870 ± 0.437 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.550 ± 0.074 | 0.484 ± 0.058 | **0.147 ± 0.019** | 0.787 ± 0.343 | 0.764 ± 1.816 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.230 ± 0.010 | 0.240 ± 0.021 | **0.196 ± 0.003** | 0.566 ± 0.321 | 0.824 ± 0.366 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.884 ± 0.040 | 0.243 ± 0.027 | **0.195 ± 0.003** | 0.737 ± 0.461 | 1.435 ± 5.669 |
| bin_elementwise_mul_2048x2048 | 2.298 ± 0.273 | **2.257 ± 0.183** | 2.314 ± 0.039 | 4.243 ± 1.080 | 2.540 ± 0.320 |
| bin_elementwise_mul_512x512 | 0.090 ± 0.006 | **0.074 ± 0.001** | 0.135 ± 0.018 | 0.460 ± 0.268 | 0.076 ± 0.024 |
| bin_matmul_1024 | 72.345 ± 12.850 | 67.208 ± 11.675 | **13.903 ± 0.224** | 62.514 ± 7.387 | 59.259 ± 8.129 |
| bin_matmul_256 | 0.887 ± 0.105 | 1.196 ± 0.738 | **0.132 ± 0.004** | 1.060 ± 0.372 | 0.925 ± 0.035 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.009 ± 0.006 | **0.004 ± 0.001** | 0.025 ± 0.005 | 0.085 ± 0.007 | 0.010 ± 0.002 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.025 ± 0.005** | 0.063 ± 0.003 | 0.079 ± 0.002 | 0.141 ± 0.013 | 0.102 ± 0.470 |
| bin_omeinsum_matmul_10x10 | 0.012 ± 0.004 | **0.006 ± 0.002** | 0.017 ± 0.001 | 0.129 ± 0.008 | 0.017 ± 0.003 |
| bin_outer_product_4096 | 5.066 ± 0.334 | 5.828 ± 1.522 | 3.557 ± 0.225 | **3.408 ± 1.372** | 248.770 ± 60.735 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 122.062 ± 18.928 | 129.880 ± 24.856 | **10.994 ± 0.903** | 57.694 ± 1.456 | 63.110 ± 7.256 |
| gm_queen5_5_3.wcsp | 5327.519 ± 549.690 | 6356.881 ± 1281.216 | **4349.617 ± 225.898** | 6168.409 ± 156.003 | 8428.575 ± 1104.678 |
| lm_batch_likelihood_brackets_4_4d | 31.604 ± 3.982 | 40.658 ± 16.198 | 15.125 ± 1.414 | **14.658 ± 1.216** | 38.625 ± 30.942 |
| lm_batch_likelihood_sentence_3_12d | 96.722 ± 20.145 | 133.254 ± 23.742 | **29.729 ± 1.367** | 61.047 ± 2.923 | 102.285 ± 43.870 |
| lm_batch_likelihood_sentence_4_4d | 33.078 ± 9.639 | 57.529 ± 26.568 | **15.832 ± 0.755** | 16.318 ± 1.242 | 36.231 ± 34.621 |
| nary_matmul_chain_64 | 0.037 ± 0.004 | 0.033 ± 0.004 | **0.025 ± 0.017** | 0.187 ± 0.004 | 0.108 ± 0.042 |
| str_matrix_chain_multiplication_100 | 15.097 ± 2.913 | 24.028 ± 7.301 | **5.629 ± 0.157** | 14.504 ± 0.427 | 19.685 ± 7.768 |
| str_mps_varying_inner_product_200 | 18.536 ± 0.537 | 24.997 ± 2.828 | **7.490 ± 0.120** | 18.643 ± 0.840 | 25.655 ± 21.246 |
| str_nw_mera_closed_120 | 2702.743 ± 432.339 | 2435.351 ± 628.585 | **380.287 ± 16.669** | 1629.634 ± 79.010 | 1873.670 ± 351.892 |
| str_nw_mera_open_26 | 1900.777 ± 164.129 | 1924.075 ± 175.034 | **245.134 ± 22.378** | 1208.808 ± 82.356 | 1127.383 ± 85.139 |
| tensornetwork_permutation_focus_step409_316 | 327.471 ± 35.261 | 341.308 ± 32.139 | 270.289 ± 3.473 | 361.939 ± 30.158 | **249.514 ± 68.090** |
| tensornetwork_permutation_light_415 | 329.078 ± 28.406 | 265.797 ± 8.269 | **221.342 ± 10.009** | 365.574 ± 51.523 | 275.954 ± 30.950 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 3.576 ± 0.283 | 3.490 ± 0.045 | **0.777 ± 0.037** | 3.996 ± 0.129 | 4.870 ± 0.437 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.550 ± 0.074 | 0.484 ± 0.058 | **0.147 ± 0.019** | 0.787 ± 0.343 | 0.764 ± 1.816 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.230 ± 0.010 | 0.240 ± 0.021 | **0.196 ± 0.003** | 0.566 ± 0.321 | 0.824 ± 0.366 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.884 ± 0.040 | 0.243 ± 0.027 | **0.195 ± 0.003** | 0.737 ± 0.461 | 1.435 ± 5.669 |
| bin_elementwise_mul_2048x2048 | 2.298 ± 0.273 | **2.257 ± 0.183** | 2.314 ± 0.039 | 4.243 ± 1.080 | 2.540 ± 0.320 |
| bin_elementwise_mul_512x512 | 0.090 ± 0.006 | **0.074 ± 0.001** | 0.135 ± 0.018 | 0.460 ± 0.268 | 0.076 ± 0.024 |
| bin_matmul_1024 | 72.345 ± 12.850 | 67.208 ± 11.675 | **13.903 ± 0.224** | 62.514 ± 7.387 | 59.259 ± 8.129 |
| bin_matmul_256 | 0.887 ± 0.105 | 1.196 ± 0.738 | **0.132 ± 0.004** | 1.060 ± 0.372 | 0.925 ± 0.035 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.009 ± 0.006 | **0.004 ± 0.001** | 0.025 ± 0.005 | 0.085 ± 0.007 | 0.010 ± 0.002 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.025 ± 0.005** | 0.063 ± 0.003 | 0.079 ± 0.002 | 0.141 ± 0.013 | 0.102 ± 0.470 |
| bin_omeinsum_matmul_10x10 | 0.012 ± 0.004 | **0.006 ± 0.002** | 0.017 ± 0.001 | 0.129 ± 0.008 | 0.017 ± 0.003 |
| bin_outer_product_4096 | 5.066 ± 0.334 | 5.828 ± 1.522 | 3.557 ± 0.225 | **3.408 ± 1.372** | 248.770 ± 60.735 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 122.062 ± 18.928 | 129.880 ± 24.856 | **10.994 ± 0.903** | 57.694 ± 1.456 | 63.110 ± 7.256 |
| gm_queen5_5_3.wcsp | 2493.459 ± 135.784 | 1603.941 ± 136.439 | **961.299 ± 103.647** | 1228.489 ± 114.827 | 2150.050 ± 205.180 |
| lm_batch_likelihood_brackets_4_4d | 39.094 ± 13.707 | 26.018 ± 2.572 | 16.082 ± 0.561 | **12.832 ± 1.612** | 30.984 ± 8.307 |
| lm_batch_likelihood_sentence_3_12d | 113.203 ± 11.335 | 99.937 ± 4.354 | **27.776 ± 0.999** | 59.794 ± 4.516 | 100.835 ± 29.189 |
| lm_batch_likelihood_sentence_4_4d | 27.962 ± 5.773 | 29.738 ± 0.455 | 16.391 ± 0.934 | **14.164 ± 0.806** | 34.114 ± 34.700 |
| nary_matmul_chain_64 | 0.037 ± 0.004 | 0.033 ± 0.004 | **0.025 ± 0.017** | 0.187 ± 0.004 | 0.108 ± 0.042 |
| str_matrix_chain_multiplication_100 | 14.643 ± 5.231 | 13.980 ± 2.093 | **5.556 ± 0.134** | 14.647 ± 1.081 | 21.787 ± 6.120 |
| str_mps_varying_inner_product_200 | 28.908 ± 4.665 | 20.408 ± 0.437 | **9.076 ± 0.124** | 23.034 ± 0.950 | 18.894 ± 8.646 |
| str_nw_mera_closed_120 | 2580.097 ± 525.628 | 2035.070 ± 174.763 | **303.057 ± 22.647** | 1502.555 ± 39.201 | 1607.462 ± 267.896 |
| str_nw_mera_open_26 | 1877.377 ± 153.724 | 1678.659 ± 333.278 | **250.952 ± 4.384** | 1191.817 ± 33.689 | 1041.862 ± 37.452 |
| tensornetwork_permutation_focus_step409_316 | 327.471 ± 35.261 | 341.308 ± 32.139 | 270.289 ± 3.473 | 361.939 ± 30.158 | **249.514 ± 68.090** |
| tensornetwork_permutation_light_415 | 329.078 ± 28.406 | 265.797 ± 8.269 | **221.342 ± 10.009** | 365.574 ± 51.523 | 275.954 ± 30.950 |

## Threads: 4

Source report: `data/results/mac-cpu/cpu/einsum/20261227_175856/report.md`.


- Suite: `cpu/einsum`
- Target profile: `mac-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/mac-cpu/cpu/einsum/20261227_175856/run.yaml`
- Timestamp: `2026-12-27T17:58:56.427449+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one suite run under `data/results/mac-cpu/cpu/einsum/20261227_175856`.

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

- `data/results/mac-cpu/cpu/einsum/20261227_175856/jax_cpu_t4_20261227_175856.log`
- `data/results/mac-cpu/cpu/einsum/20261227_175856/julia_omeinsum_t4_20261227_175856.log`
- `data/results/mac-cpu/cpu/einsum/20261227_175856/pytorch_cpu_t4_20261227_175856.log`
- `data/results/mac-cpu/cpu/einsum/20261227_175856/tenferro_eager_t4_20261227_175856.log`
- `data/results/mac-cpu/cpu/einsum/20261227_175856/tenferro_trace_t4_20261227_175856.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 4.461 ± 0.188 | 2.473 ± 0.066 | **0.590 ± 0.011** | 1.439 ± 0.049 | 85.190 ± 61.401 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.656 ± 0.053 | 0.395 ± 0.008 | **0.120 ± 0.001** | 0.602 ± 0.031 | 1.134 ± 1.810 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.192 ± 0.044 | **0.161 ± 0.015** | 0.169 ± 0.001 | 0.349 ± 0.021 | 0.841 ± 0.435 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.296 ± 0.052 | **0.160 ± 0.005** | 0.173 ± 0.003 | 0.370 ± 0.024 | 1.249 ± 0.521 |
| bin_elementwise_mul_2048x2048 | 2.529 ± 0.068 | **1.852 ± 0.019** | 1.876 ± 0.032 | 2.737 ± 0.628 | 2.484 ± 0.065 |
| bin_elementwise_mul_512x512 | 0.101 ± 0.114 | 0.085 ± 0.020 | **0.075 ± 0.003** | 0.273 ± 0.026 | 0.089 ± 0.050 |
| bin_matmul_1024 | 24.619 ± 3.055 | 17.651 ± 1.558 | **8.897 ± 0.713** | 17.869 ± 0.669 | 30.242 ± 2.032 |
| bin_matmul_256 | 0.686 ± 0.068 | 0.444 ± 0.009 | **0.118 ± 0.001** | 0.497 ± 0.066 | 4.194 ± 3.915 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.006 ± 0.000 | **0.003 ± 0.000** | 0.017 ± 0.001 | 0.083 ± 0.006 | 0.009 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.022 ± 0.005 | **0.020 ± 0.003** | 0.069 ± 0.002 | 0.180 ± 0.013 | 0.089 ± 0.009 |
| bin_omeinsum_matmul_10x10 | 0.010 ± 0.002 | **0.006 ± 0.002** | 0.015 ± 0.001 | 0.080 ± 0.017 | 0.019 ± 0.004 |
| bin_outer_product_4096 | 2.882 ± 0.047 | **2.072 ± 0.012** | 2.275 ± 0.024 | 2.223 ± 0.029 | 225.526 ± 56.317 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 58.854 ± 11.055 | 38.684 ± 3.579 | **10.310 ± 0.266** | 19.572 ± 0.463 | 43.475 ± 10.810 |
| gm_queen5_5_3.wcsp | 2240.090 ± 387.598 | 2520.924 ± 640.169 | **1808.504 ± 600.803** | 3270.177 ± 677.018 | 9414.469 ± 402.031 |
| lm_batch_likelihood_brackets_4_4d | 17.086 ± 0.555 | 16.996 ± 0.612 | **11.414 ± 1.057** | 13.636 ± 0.456 | 157.646 ± 109.523 |
| lm_batch_likelihood_sentence_3_12d | 39.413 ± 0.975 | 44.364 ± 2.506 | **23.477 ± 0.860** | 35.328 ± 3.348 | 107.044 ± 15.851 |
| lm_batch_likelihood_sentence_4_4d | 19.040 ± 2.195 | 19.233 ± 0.684 | **11.874 ± 0.976** | 17.614 ± 0.543 | 64.698 ± 10.847 |
| nary_matmul_chain_64 | 0.064 ± 0.022 | 0.036 ± 0.004 | **0.022 ± 0.001** | 0.123 ± 0.020 | 0.050 ± 0.005 |
| str_matrix_chain_multiplication_100 | 9.183 ± 2.476 | 9.139 ± 1.369 | **4.794 ± 0.320** | 9.992 ± 0.140 | 292.569 ± 97.358 |
| str_mps_varying_inner_product_200 | 25.808 ± 2.869 | 22.960 ± 1.890 | **7.489 ± 0.234** | 18.191 ± 0.468 | 21.778 ± 7.905 |
| str_nw_mera_closed_120 | 976.879 ± 69.279 | 973.249 ± 68.134 | **330.230 ± 35.844** | 461.105 ± 54.413 | 901.727 ± 104.297 |
| str_nw_mera_open_26 | 597.435 ± 59.641 | 665.177 ± 70.574 | **209.267 ± 13.149** | 373.108 ± 32.882 | 698.938 ± 190.247 |
| tensornetwork_permutation_focus_step409_316 | **99.422 ± 10.749** | 143.386 ± 22.485 | 127.336 ± 17.845 | 203.902 ± 3.219 | 394.465 ± 57.332 |
| tensornetwork_permutation_light_415 | **102.395 ± 12.909** | 113.281 ± 10.522 | 109.814 ± 15.354 | 214.904 ± 27.111 | 380.824 ± 21.505 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 4.461 ± 0.188 | 2.473 ± 0.066 | **0.590 ± 0.011** | 1.439 ± 0.049 | 85.190 ± 61.401 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.656 ± 0.053 | 0.395 ± 0.008 | **0.120 ± 0.001** | 0.602 ± 0.031 | 1.134 ± 1.810 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.192 ± 0.044 | **0.161 ± 0.015** | 0.169 ± 0.001 | 0.349 ± 0.021 | 0.841 ± 0.435 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.296 ± 0.052 | **0.160 ± 0.005** | 0.173 ± 0.003 | 0.370 ± 0.024 | 1.249 ± 0.521 |
| bin_elementwise_mul_2048x2048 | 2.529 ± 0.068 | **1.852 ± 0.019** | 1.876 ± 0.032 | 2.737 ± 0.628 | 2.484 ± 0.065 |
| bin_elementwise_mul_512x512 | 0.101 ± 0.114 | 0.085 ± 0.020 | **0.075 ± 0.003** | 0.273 ± 0.026 | 0.089 ± 0.050 |
| bin_matmul_1024 | 24.619 ± 3.055 | 17.651 ± 1.558 | **8.897 ± 0.713** | 17.869 ± 0.669 | 30.242 ± 2.032 |
| bin_matmul_256 | 0.686 ± 0.068 | 0.444 ± 0.009 | **0.118 ± 0.001** | 0.497 ± 0.066 | 4.194 ± 3.915 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.006 ± 0.000 | **0.003 ± 0.000** | 0.017 ± 0.001 | 0.083 ± 0.006 | 0.009 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.022 ± 0.005 | **0.020 ± 0.003** | 0.069 ± 0.002 | 0.180 ± 0.013 | 0.089 ± 0.009 |
| bin_omeinsum_matmul_10x10 | 0.010 ± 0.002 | **0.006 ± 0.002** | 0.015 ± 0.001 | 0.080 ± 0.017 | 0.019 ± 0.004 |
| bin_outer_product_4096 | 2.882 ± 0.047 | **2.072 ± 0.012** | 2.275 ± 0.024 | 2.223 ± 0.029 | 225.526 ± 56.317 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 58.854 ± 11.055 | 38.684 ± 3.579 | **10.310 ± 0.266** | 19.572 ± 0.463 | 43.475 ± 10.810 |
| gm_queen5_5_3.wcsp | 873.337 ± 95.440 | 779.674 ± 38.282 | **433.315 ± 23.232** | 598.191 ± 73.373 | 1200.919 ± 274.839 |
| lm_batch_likelihood_brackets_4_4d | 17.894 ± 1.140 | 20.051 ± 0.300 | 14.431 ± 0.582 | **14.141 ± 1.199** | 83.662 ± 10.483 |
| lm_batch_likelihood_sentence_3_12d | 42.902 ± 0.951 | 47.103 ± 0.709 | **26.057 ± 1.050** | 28.183 ± 0.782 | 101.259 ± 39.138 |
| lm_batch_likelihood_sentence_4_4d | 17.586 ± 0.842 | 17.764 ± 0.210 | **12.211 ± 0.089** | 14.508 ± 0.690 | 95.659 ± 40.736 |
| nary_matmul_chain_64 | 0.064 ± 0.022 | 0.036 ± 0.004 | **0.022 ± 0.001** | 0.123 ± 0.020 | 0.050 ± 0.005 |
| str_matrix_chain_multiplication_100 | 12.519 ± 0.422 | 8.732 ± 0.076 | **4.687 ± 0.041** | 14.080 ± 1.133 | 261.227 ± 28.833 |
| str_mps_varying_inner_product_200 | 31.196 ± 10.937 | 23.433 ± 0.342 | **9.608 ± 0.047** | 21.015 ± 1.323 | 46.055 ± 14.040 |
| str_nw_mera_closed_120 | 951.374 ± 34.711 | 1016.905 ± 127.509 | **250.861 ± 16.673** | 495.228 ± 112.726 | 825.384 ± 401.559 |
| str_nw_mera_open_26 | 603.048 ± 117.254 | 671.615 ± 99.479 | **207.449 ± 3.298** | 502.776 ± 89.488 | 888.404 ± 98.800 |
| tensornetwork_permutation_focus_step409_316 | **99.422 ± 10.749** | 143.386 ± 22.485 | 127.336 ± 17.845 | 203.902 ± 3.219 | 394.465 ± 57.332 |
| tensornetwork_permutation_light_415 | **102.395 ± 12.909** | 113.281 ± 10.522 | 109.814 ± 15.354 | 214.904 ± 27.111 | 380.824 ± 21.505 |
