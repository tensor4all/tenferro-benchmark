# CPU Einsum Benchmark Results

- Target profile: `mac-cpu`
- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`
- Benchmark commit: `bc8f4698f9340d07b411c27738e66c6c7e712cc3`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/mac-cpu/cpu/einsum/20261213_172430/report.md`.


- Suite: `cpu/einsum`
- Target profile: `mac-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/mac-cpu/cpu/einsum/20261213_172430/run.yaml`
- Timestamp: `2026-12-13T17:24:30.515709+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one suite run under `data/results/mac-cpu/cpu/einsum/20261213_172430`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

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

- `data/results/mac-cpu/cpu/einsum/20261213_172430/jax_cpu_t1_20261213_172430.log`
- `data/results/mac-cpu/cpu/einsum/20261213_172430/julia_omeinsum_t1_20261213_172430.log`
- `data/results/mac-cpu/cpu/einsum/20261213_172430/pytorch_cpu_t1_20261213_172430.log`
- `data/results/mac-cpu/cpu/einsum/20261213_172430/tenferro_eager_t1_20261213_172430.log`
- `data/results/mac-cpu/cpu/einsum/20261213_172430/tenferro_trace_t1_20261213_172430.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 4.721 ± 1.303 | 3.594 ± 0.166 | **0.757 ± 0.057** | 4.962 ± 0.967 | 5.145 ± 5.917 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.554 ± 0.010 | 0.499 ± 0.046 | **0.135 ± 0.008** | 0.896 ± 0.380 | 0.949 ± 0.467 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | **0.232 ± 0.005** | 0.256 ± 0.108 | 0.246 ± 0.006 | 0.675 ± 0.815 | 0.945 ± 1.373 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.975 ± 0.103 | 0.567 ± 0.067 | **0.251 ± 0.005** | 0.552 ± 0.086 | 1.292 ± 5.441 |
| bin_elementwise_mul_2048x2048 | 2.615 ± 0.604 | **2.304 ± 0.235** | 2.375 ± 0.514 | 4.814 ± 1.258 | 2.532 ± 0.100 |
| bin_elementwise_mul_512x512 | 0.089 ± 0.015 | 0.079 ± 0.010 | 0.109 ± 0.011 | 0.414 ± 0.136 | **0.078 ± 0.009** |
| bin_matmul_1024 | 68.221 ± 14.709 | 54.154 ± 10.766 | **11.212 ± 3.370** | 57.551 ± 6.793 | 55.829 ± 5.196 |
| bin_matmul_256 | 0.991 ± 0.106 | 0.883 ± 0.114 | **0.131 ± 0.008** | 0.950 ± 0.042 | 1.003 ± 0.942 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.009 ± 0.002 | **0.004 ± 0.000** | 0.021 ± 0.002 | 0.093 ± 0.011 | 0.032 ± 0.011 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.022 ± 0.002** | 0.023 ± 0.001 | 0.079 ± 0.006 | 0.203 ± 0.041 | 0.114 ± 0.094 |
| bin_omeinsum_matmul_10x10 | 0.012 ± 0.000 | **0.007 ± 0.000** | 0.016 ± 0.001 | 0.167 ± 0.105 | 0.022 ± 0.009 |
| bin_outer_product_4096 | 6.421 ± 1.379 | 5.875 ± 0.972 | 3.600 ± 0.350 | **2.821 ± 0.159** | 229.074 ± 24.745 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 115.478 ± 15.765 | 93.656 ± 7.959 | **11.060 ± 2.141** | 65.022 ± 14.183 | 64.291 ± 11.130 |
| gm_queen5_5_3.wcsp | 5729.244 ± 730.208 | 5111.961 ± 2933.422 | **4892.994 ± 311.679** | 6024.412 ± 1526.301 | 8148.489 ± 517.322 |
| lm_batch_likelihood_brackets_4_4d | 28.181 ± 4.100 | 25.619 ± 2.304 | **17.382 ± 4.145** | 17.975 ± 4.414 | 25.863 ± 28.348 |
| lm_batch_likelihood_sentence_3_12d | 120.565 ± 26.198 | 94.197 ± 18.211 | **27.694 ± 5.033** | 75.060 ± 20.945 | 85.558 ± 33.443 |
| lm_batch_likelihood_sentence_4_4d | 40.088 ± 18.752 | 29.697 ± 0.832 | **15.749 ± 3.036** | 25.268 ± 10.824 | 28.653 ± 23.939 |
| nary_matmul_chain_64 | 0.037 ± 0.005 | 0.041 ± 0.008 | **0.023 ± 0.008** | 0.319 ± 0.166 | 0.106 ± 0.016 |
| str_matrix_chain_multiplication_100 | 14.195 ± 2.673 | 13.303 ± 1.007 | **5.414 ± 0.491** | 16.613 ± 1.445 | 16.703 ± 3.022 |
| str_mps_varying_inner_product_200 | 23.324 ± 9.673 | 17.289 ± 1.068 | **7.385 ± 0.629** | 26.122 ± 5.322 | 18.661 ± 4.053 |
| str_nw_mera_closed_120 | 2892.317 ± 391.422 | 2123.530 ± 116.661 | **394.649 ± 32.810** | 1788.000 ± 202.386 | 1416.193 ± 373.690 |
| str_nw_mera_open_26 | 1914.787 ± 260.700 | 1540.771 ± 100.694 | **231.902 ± 20.226** | 1502.665 ± 377.674 | 1500.565 ± 418.175 |
| tensornetwork_permutation_focus_step409_316 | 344.728 ± 41.677 | 333.555 ± 19.751 | 241.342 ± 16.906 | 563.812 ± 187.711 | **236.090 ± 51.286** |
| tensornetwork_permutation_light_415 | 431.274 ± 80.348 | 270.708 ± 24.186 | **230.841 ± 44.020** | 561.964 ± 96.860 | 236.975 ± 17.878 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 4.721 ± 1.303 | 3.594 ± 0.166 | **0.757 ± 0.057** | 4.962 ± 0.967 | 5.145 ± 5.917 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.554 ± 0.010 | 0.499 ± 0.046 | **0.135 ± 0.008** | 0.896 ± 0.380 | 0.949 ± 0.467 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | **0.232 ± 0.005** | 0.256 ± 0.108 | 0.246 ± 0.006 | 0.675 ± 0.815 | 0.945 ± 1.373 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.975 ± 0.103 | 0.567 ± 0.067 | **0.251 ± 0.005** | 0.552 ± 0.086 | 1.292 ± 5.441 |
| bin_elementwise_mul_2048x2048 | 2.615 ± 0.604 | **2.304 ± 0.235** | 2.375 ± 0.514 | 4.814 ± 1.258 | 2.532 ± 0.100 |
| bin_elementwise_mul_512x512 | 0.089 ± 0.015 | 0.079 ± 0.010 | 0.109 ± 0.011 | 0.414 ± 0.136 | **0.078 ± 0.009** |
| bin_matmul_1024 | 68.221 ± 14.709 | 54.154 ± 10.766 | **11.212 ± 3.370** | 57.551 ± 6.793 | 55.829 ± 5.196 |
| bin_matmul_256 | 0.991 ± 0.106 | 0.883 ± 0.114 | **0.131 ± 0.008** | 0.950 ± 0.042 | 1.003 ± 0.942 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.009 ± 0.002 | **0.004 ± 0.000** | 0.021 ± 0.002 | 0.093 ± 0.011 | 0.032 ± 0.011 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.022 ± 0.002** | 0.023 ± 0.001 | 0.079 ± 0.006 | 0.203 ± 0.041 | 0.114 ± 0.094 |
| bin_omeinsum_matmul_10x10 | 0.012 ± 0.000 | **0.007 ± 0.000** | 0.016 ± 0.001 | 0.167 ± 0.105 | 0.022 ± 0.009 |
| bin_outer_product_4096 | 6.421 ± 1.379 | 5.875 ± 0.972 | 3.600 ± 0.350 | **2.821 ± 0.159** | 229.074 ± 24.745 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 115.478 ± 15.765 | 93.656 ± 7.959 | **11.060 ± 2.141** | 65.022 ± 14.183 | 64.291 ± 11.130 |
| gm_queen5_5_3.wcsp | 2232.106 ± 585.617 | 1591.166 ± 163.368 | **1091.875 ± 154.166** | 1673.001 ± 471.797 | 2178.750 ± 983.104 |
| lm_batch_likelihood_brackets_4_4d | 31.505 ± 11.046 | 27.980 ± 4.236 | 22.891 ± 9.911 | **17.030 ± 2.191** | 26.263 ± 9.229 |
| lm_batch_likelihood_sentence_3_12d | 91.539 ± 31.242 | 98.647 ± 8.023 | **37.280 ± 11.208** | 70.743 ± 18.685 | 100.061 ± 46.013 |
| lm_batch_likelihood_sentence_4_4d | 31.297 ± 6.629 | 37.686 ± 9.706 | **21.628 ± 7.240** | 21.653 ± 4.044 | 37.780 ± 25.498 |
| nary_matmul_chain_64 | 0.037 ± 0.005 | 0.041 ± 0.008 | **0.023 ± 0.008** | 0.319 ± 0.166 | 0.106 ± 0.016 |
| str_matrix_chain_multiplication_100 | 13.781 ± 0.810 | 14.939 ± 6.103 | **6.713 ± 2.445** | 16.391 ± 3.780 | 20.081 ± 4.928 |
| str_mps_varying_inner_product_200 | 20.940 ± 1.791 | 21.289 ± 6.880 | **11.783 ± 6.105** | 24.849 ± 3.508 | 22.863 ± 8.125 |
| str_nw_mera_closed_120 | 2278.561 ± 212.500 | 2114.545 ± 80.408 | **398.923 ± 49.564** | 1611.551 ± 238.020 | 1408.661 ± 116.465 |
| str_nw_mera_open_26 | 1450.226 ± 145.952 | 2074.923 ± 330.529 | **367.382 ± 92.955** | 1321.171 ± 161.800 | 1084.552 ± 185.466 |
| tensornetwork_permutation_focus_step409_316 | 344.728 ± 41.677 | 333.555 ± 19.751 | 241.342 ± 16.906 | 563.812 ± 187.711 | **236.090 ± 51.286** |
| tensornetwork_permutation_light_415 | 431.274 ± 80.348 | 270.708 ± 24.186 | **230.841 ± 44.020** | 561.964 ± 96.860 | 236.975 ± 17.878 |

## Threads: 4

Source report: `data/results/mac-cpu/cpu/einsum/20261213_180232/report.md`.


- Suite: `cpu/einsum`
- Target profile: `mac-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/mac-cpu/cpu/einsum/20261213_180232/run.yaml`
- Timestamp: `2026-12-13T18:02:32.676276+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one suite run under `data/results/mac-cpu/cpu/einsum/20261213_180232`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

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

- `data/results/mac-cpu/cpu/einsum/20261213_180232/jax_cpu_t4_20261213_180232.log`
- `data/results/mac-cpu/cpu/einsum/20261213_180232/julia_omeinsum_t4_20261213_180232.log`
- `data/results/mac-cpu/cpu/einsum/20261213_180232/pytorch_cpu_t4_20261213_180232.log`
- `data/results/mac-cpu/cpu/einsum/20261213_180232/tenferro_eager_t4_20261213_180232.log`
- `data/results/mac-cpu/cpu/einsum/20261213_180232/tenferro_trace_t4_20261213_180232.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 6.267 ± 2.743 | 4.786 ± 0.679 | **0.700 ± 0.049** | 2.872 ± 0.134 | 104.972 ± 96.485 |
| bin_batched_matmul_b32_m64_n64_k64 | 1.129 ± 0.749 | 1.055 ± 0.194 | **0.121 ± 0.008** | 0.792 ± 0.066 | 0.702 ± 1.487 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.314 ± 0.105 | 0.434 ± 0.064 | **0.226 ± 0.036** | 0.610 ± 0.139 | 1.363 ± 1.514 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.541 ± 0.273 | **0.209 ± 0.049** | 0.242 ± 0.042 | 0.530 ± 0.248 | 1.282 ± 0.248 |
| bin_elementwise_mul_2048x2048 | 2.806 ± 0.197 | 2.590 ± 0.136 | 2.755 ± 0.280 | 3.504 ± 0.159 | **2.545 ± 0.428** |
| bin_elementwise_mul_512x512 | 0.147 ± 0.114 | 0.131 ± 0.073 | 0.174 ± 0.084 | 0.469 ± 0.130 | **0.084 ± 0.041** |
| bin_matmul_1024 | 32.844 ± 7.140 | 28.193 ± 2.126 | **12.229 ± 1.889** | 24.066 ± 5.959 | 45.181 ± 11.578 |
| bin_matmul_256 | 1.410 ± 0.745 | 0.672 ± 0.041 | **0.129 ± 0.002** | 0.952 ± 0.180 | 3.542 ± 2.301 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.009 ± 0.001 | **0.005 ± 0.000** | 0.018 ± 0.001 | 0.088 ± 0.007 | 0.009 ± 0.000 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.028 ± 0.049** | **0.028 ± 0.003** | 0.078 ± 0.005 | 0.181 ± 0.008 | 0.088 ± 0.007 |
| bin_omeinsum_matmul_10x10 | 0.013 ± 0.003 | **0.008 ± 0.002** | 0.016 ± 0.001 | 0.172 ± 0.034 | 0.018 ± 0.000 |
| bin_outer_product_4096 | 3.299 ± 1.487 | **3.072 ± 0.080** | 4.285 ± 2.507 | 3.411 ± 0.270 | 233.060 ± 21.965 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 53.968 ± 6.059 | 52.496 ± 3.302 | **16.323 ± 6.358** | 28.896 ± 3.766 | 43.218 ± 10.511 |
| gm_queen5_5_3.wcsp | **2878.816 ± 624.590** | 5376.321 ± 320.955 | 3565.881 ± 431.797 | 5359.178 ± 963.964 | 9931.007 ± 1331.663 |
| lm_batch_likelihood_brackets_4_4d | 29.544 ± 8.777 | 35.898 ± 6.622 | 21.491 ± 7.302 | **20.998 ± 6.914** | 199.728 ± 69.962 |
| lm_batch_likelihood_sentence_3_12d | 59.916 ± 12.247 | 92.253 ± 17.552 | **28.040 ± 6.319** | 47.291 ± 10.367 | 109.028 ± 22.231 |
| lm_batch_likelihood_sentence_4_4d | 27.194 ± 7.509 | 35.140 ± 6.953 | **17.586 ± 5.058** | 21.689 ± 1.515 | 99.533 ± 24.850 |
| nary_matmul_chain_64 | 0.072 ± 0.019 | 0.102 ± 0.007 | **0.023 ± 0.001** | 0.227 ± 0.016 | 0.098 ± 0.021 |
| str_matrix_chain_multiplication_100 | 18.973 ± 7.484 | 17.535 ± 2.257 | **5.676 ± 0.360** | 20.425 ± 5.382 | 280.014 ± 48.566 |
| str_mps_varying_inner_product_200 | 36.960 ± 1.627 | 44.985 ± 1.718 | **9.297 ± 0.676** | 31.895 ± 6.586 | 22.115 ± 6.187 |
| str_nw_mera_closed_120 | 1508.376 ± 167.396 | 1327.392 ± 185.517 | **362.984 ± 69.168** | 680.521 ± 83.869 | 1015.089 ± 166.967 |
| str_nw_mera_open_26 | 873.553 ± 70.231 | 990.786 ± 252.129 | **236.203 ± 10.044** | 529.138 ± 97.675 | 923.953 ± 223.515 |
| tensornetwork_permutation_focus_step409_316 | 196.903 ± 59.147 | 236.957 ± 50.132 | **181.584 ± 17.535** | 241.108 ± 20.145 | 464.178 ± 56.211 |
| tensornetwork_permutation_light_415 | 153.294 ± 18.469 | **126.766 ± 6.898** | 170.358 ± 47.495 | 243.316 ± 6.153 | 454.883 ± 70.072 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 6.267 ± 2.743 | 4.786 ± 0.679 | **0.700 ± 0.049** | 2.872 ± 0.134 | 104.972 ± 96.485 |
| bin_batched_matmul_b32_m64_n64_k64 | 1.129 ± 0.749 | 1.055 ± 0.194 | **0.121 ± 0.008** | 0.792 ± 0.066 | 0.702 ± 1.487 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.314 ± 0.105 | 0.434 ± 0.064 | **0.226 ± 0.036** | 0.610 ± 0.139 | 1.363 ± 1.514 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.541 ± 0.273 | **0.209 ± 0.049** | 0.242 ± 0.042 | 0.530 ± 0.248 | 1.282 ± 0.248 |
| bin_elementwise_mul_2048x2048 | 2.806 ± 0.197 | 2.590 ± 0.136 | 2.755 ± 0.280 | 3.504 ± 0.159 | **2.545 ± 0.428** |
| bin_elementwise_mul_512x512 | 0.147 ± 0.114 | 0.131 ± 0.073 | 0.174 ± 0.084 | 0.469 ± 0.130 | **0.084 ± 0.041** |
| bin_matmul_1024 | 32.844 ± 7.140 | 28.193 ± 2.126 | **12.229 ± 1.889** | 24.066 ± 5.959 | 45.181 ± 11.578 |
| bin_matmul_256 | 1.410 ± 0.745 | 0.672 ± 0.041 | **0.129 ± 0.002** | 0.952 ± 0.180 | 3.542 ± 2.301 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.009 ± 0.001 | **0.005 ± 0.000** | 0.018 ± 0.001 | 0.088 ± 0.007 | 0.009 ± 0.000 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.028 ± 0.049** | **0.028 ± 0.003** | 0.078 ± 0.005 | 0.181 ± 0.008 | 0.088 ± 0.007 |
| bin_omeinsum_matmul_10x10 | 0.013 ± 0.003 | **0.008 ± 0.002** | 0.016 ± 0.001 | 0.172 ± 0.034 | 0.018 ± 0.000 |
| bin_outer_product_4096 | 3.299 ± 1.487 | **3.072 ± 0.080** | 4.285 ± 2.507 | 3.411 ± 0.270 | 233.060 ± 21.965 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 53.968 ± 6.059 | 52.496 ± 3.302 | **16.323 ± 6.358** | 28.896 ± 3.766 | 43.218 ± 10.511 |
| gm_queen5_5_3.wcsp | 1361.766 ± 239.791 | 1049.337 ± 157.862 | **647.270 ± 46.898** | 706.295 ± 78.804 | 1855.040 ± 228.206 |
| lm_batch_likelihood_brackets_4_4d | 25.612 ± 3.873 | 25.408 ± 2.633 | 22.663 ± 4.066 | **19.696 ± 0.510** | 123.277 ± 52.125 |
| lm_batch_likelihood_sentence_3_12d | 57.367 ± 11.118 | 72.952 ± 11.759 | **32.309 ± 2.265** | 39.809 ± 2.849 | 144.365 ± 96.562 |
| lm_batch_likelihood_sentence_4_4d | 22.122 ± 8.545 | 31.315 ± 3.405 | 22.487 ± 3.939 | **21.468 ± 2.650** | 104.482 ± 42.373 |
| nary_matmul_chain_64 | 0.072 ± 0.019 | 0.102 ± 0.007 | **0.023 ± 0.001** | 0.227 ± 0.016 | 0.098 ± 0.021 |
| str_matrix_chain_multiplication_100 | 14.951 ± 0.907 | 16.972 ± 1.719 | **5.601 ± 0.265** | 18.184 ± 0.807 | 282.730 ± 72.661 |
| str_mps_varying_inner_product_200 | 45.591 ± 3.858 | 48.997 ± 3.704 | **16.681 ± 4.070** | 35.578 ± 13.484 | 19.378 ± 27.690 |
| str_nw_mera_closed_120 | 1436.592 ± 111.435 | 1353.271 ± 206.419 | **319.025 ± 34.556** | 584.029 ± 21.288 | 842.298 ± 86.238 |
| str_nw_mera_open_26 | 937.030 ± 178.447 | 808.479 ± 142.708 | **258.063 ± 33.891** | 523.119 ± 51.650 | 888.453 ± 246.338 |
| tensornetwork_permutation_focus_step409_316 | 196.903 ± 59.147 | 236.957 ± 50.132 | **181.584 ± 17.535** | 241.108 ± 20.145 | 464.178 ± 56.211 |
| tensornetwork_permutation_light_415 | 153.294 ± 18.469 | **126.766 ± 6.898** | 170.358 ± 47.495 | 243.316 ± 6.153 | 454.883 ± 70.072 |
