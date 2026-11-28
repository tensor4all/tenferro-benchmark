# CPU Einsum Benchmark Results

- Target profile: `mac-cpu`
- tenferro-rs commit: `1ba9f33521691170c763dfce9b6c9bb56ca523c2`
- Benchmark commit: `d6cec71db99b06c18cedb6c1ed29639e47bfa54f`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/mac-cpu/cpu/einsum/20261128_172354/report.md`.


- Suite: `cpu/einsum`
- Target profile: `mac-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/mac-cpu/cpu/einsum/20261128_172354/run.yaml`
- Timestamp: `2026-11-28T17:23:55.056266+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one suite run under `data/results/mac-cpu/cpu/einsum/20261128_172354`.

- tenferro-rs commit: `1ba9f33521691170c763dfce9b6c9bb56ca523c2`

### CPU Information

- Model: `Apple M1 (Virtual)`
- Vendor: `Apple`
- Logical CPUs: `3`
- Physical CPUs: `3`
- Sockets: `1`
- Cores per socket: `3`
- Threads per core: `1`
- NUMA nodes: `1`
- Performance levels: `Standard: 3 physical / 3 logical (L1i 128 KiB, L1d 64 KiB, L2 4 MiB, 3 CPUs/L2)`
- Python platform: `macOS-26.7.2-arm64-arm-64bit-Mach-O`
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

- Julia: version `1.13.4`, OMEinsum.jl `0.9.4`, BLAS provider `LBTConfig([ILP64] libopenblas64_.0.3.30.dylib)`, probe threads `1`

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

- `data/results/mac-cpu/cpu/einsum/20261128_172354/jax_cpu_t1_20261128_172354.log`
- `data/results/mac-cpu/cpu/einsum/20261128_172354/julia_omeinsum_t1_20261128_172354.log`
- `data/results/mac-cpu/cpu/einsum/20261128_172354/pytorch_cpu_t1_20261128_172354.log`
- `data/results/mac-cpu/cpu/einsum/20261128_172354/tenferro_eager_t1_20261128_172354.log`
- `data/results/mac-cpu/cpu/einsum/20261128_172354/tenferro_trace_t1_20261128_172354.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 4.100 ± 0.158 | 4.371 ± 1.166 | **1.360 ± 0.847** | 4.199 ± 0.116 | 5.461 ± 1.084 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.556 ± 0.059 | 0.601 ± 0.273 | **0.148 ± 0.017** | 0.749 ± 0.070 | 0.926 ± 2.309 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | **0.232 ± 0.033** | 0.253 ± 0.170 | 0.278 ± 0.473 | 0.589 ± 0.083 | 1.113 ± 1.087 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.911 ± 0.059 | 0.270 ± 0.058 | **0.243 ± 0.080** | 0.546 ± 0.068 | 1.520 ± 5.866 |
| bin_elementwise_mul_2048x2048 | **2.133 ± 0.213** | 2.687 ± 0.470 | 3.576 ± 0.768 | 3.595 ± 0.245 | 2.903 ± 0.643 |
| bin_elementwise_mul_512x512 | 0.081 ± 0.007 | **0.078 ± 0.002** | 0.090 ± 0.184 | 0.350 ± 0.048 | 0.099 ± 0.234 |
| bin_matmul_1024 | 80.155 ± 23.423 | 77.648 ± 17.913 | **27.088 ± 10.366** | 61.414 ± 8.550 | 68.768 ± 8.566 |
| bin_matmul_256 | 0.903 ± 1.824 | 0.979 ± 0.179 | **0.594 ± 0.494** | 1.067 ± 0.097 | 1.373 ± 0.268 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.007 ± 0.000 | **0.004 ± 0.000** | 0.065 ± 0.048 | 0.093 ± 0.013 | 0.012 ± 0.006 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.022 ± 0.000** | 0.025 ± 0.015 | 0.262 ± 0.064 | 0.187 ± 0.036 | 0.101 ± 0.018 |
| bin_omeinsum_matmul_10x10 | 0.013 ± 0.000 | **0.007 ± 0.000** | 0.021 ± 0.036 | 0.069 ± 0.006 | 0.030 ± 0.014 |
| bin_outer_product_4096 | 5.191 ± 1.716 | 6.772 ± 2.613 | 6.544 ± 3.809 | **3.827 ± 1.123** | 228.299 ± 19.543 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 138.652 ± 22.590 | 138.671 ± 25.772 | **16.046 ± 5.202** | 65.583 ± 9.373 | 65.759 ± 7.171 |
| gm_queen5_5_3.wcsp | 8901.108 ± 616.104 | 5669.028 ± 516.720 | **4734.917 ± 320.796** | 7284.747 ± 349.438 | 9402.475 ± 1841.358 |
| lm_batch_likelihood_brackets_4_4d | 35.336 ± 4.709 | 24.195 ± 0.715 | **14.077 ± 3.003** | 14.213 ± 3.713 | 24.126 ± 7.090 |
| lm_batch_likelihood_sentence_3_12d | 123.018 ± 21.122 | 88.564 ± 8.743 | **36.281 ± 8.442** | 64.567 ± 3.463 | 72.128 ± 10.426 |
| lm_batch_likelihood_sentence_4_4d | 38.079 ± 10.005 | 24.309 ± 0.354 | **19.440 ± 4.081** | 19.464 ± 1.957 | 27.358 ± 4.404 |
| nary_matmul_chain_64 | 0.054 ± 0.087 | **0.034 ± 0.001** | 0.036 ± 0.009 | 0.223 ± 0.055 | 0.255 ± 0.167 |
| str_matrix_chain_multiplication_100 | 15.505 ± 3.729 | 14.178 ± 1.543 | **6.116 ± 1.775** | 16.520 ± 1.649 | 20.441 ± 4.802 |
| str_mps_varying_inner_product_200 | 21.217 ± 3.797 | 18.794 ± 1.030 | **8.287 ± 0.315** | 19.845 ± 1.482 | 34.100 ± 15.206 |
| str_nw_mera_closed_120 | 3339.399 ± 389.457 | 2310.020 ± 346.180 | **451.279 ± 78.921** | 1870.794 ± 136.576 | 2159.481 ± 302.362 |
| str_nw_mera_open_26 | 2188.806 ± 264.990 | 2471.693 ± 411.565 | **314.035 ± 47.419** | 1321.996 ± 182.594 | 1582.398 ± 187.352 |
| tensornetwork_permutation_focus_step409_316 | 426.775 ± 103.029 | 365.352 ± 25.235 | 293.083 ± 40.005 | 463.978 ± 91.670 | **265.509 ± 52.128** |
| tensornetwork_permutation_light_415 | 371.037 ± 61.532 | 295.444 ± 56.611 | **247.176 ± 20.367** | 457.748 ± 70.906 | 272.734 ± 43.030 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 4.100 ± 0.158 | 4.371 ± 1.166 | **1.360 ± 0.847** | 4.199 ± 0.116 | 5.461 ± 1.084 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.556 ± 0.059 | 0.601 ± 0.273 | **0.148 ± 0.017** | 0.749 ± 0.070 | 0.926 ± 2.309 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | **0.232 ± 0.033** | 0.253 ± 0.170 | 0.278 ± 0.473 | 0.589 ± 0.083 | 1.113 ± 1.087 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.911 ± 0.059 | 0.270 ± 0.058 | **0.243 ± 0.080** | 0.546 ± 0.068 | 1.520 ± 5.866 |
| bin_elementwise_mul_2048x2048 | **2.133 ± 0.213** | 2.687 ± 0.470 | 3.576 ± 0.768 | 3.595 ± 0.245 | 2.903 ± 0.643 |
| bin_elementwise_mul_512x512 | 0.081 ± 0.007 | **0.078 ± 0.002** | 0.090 ± 0.184 | 0.350 ± 0.048 | 0.099 ± 0.234 |
| bin_matmul_1024 | 80.155 ± 23.423 | 77.648 ± 17.913 | **27.088 ± 10.366** | 61.414 ± 8.550 | 68.768 ± 8.566 |
| bin_matmul_256 | 0.903 ± 1.824 | 0.979 ± 0.179 | **0.594 ± 0.494** | 1.067 ± 0.097 | 1.373 ± 0.268 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.007 ± 0.000 | **0.004 ± 0.000** | 0.065 ± 0.048 | 0.093 ± 0.013 | 0.012 ± 0.006 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.022 ± 0.000** | 0.025 ± 0.015 | 0.262 ± 0.064 | 0.187 ± 0.036 | 0.101 ± 0.018 |
| bin_omeinsum_matmul_10x10 | 0.013 ± 0.000 | **0.007 ± 0.000** | 0.021 ± 0.036 | 0.069 ± 0.006 | 0.030 ± 0.014 |
| bin_outer_product_4096 | 5.191 ± 1.716 | 6.772 ± 2.613 | 6.544 ± 3.809 | **3.827 ± 1.123** | 228.299 ± 19.543 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 138.652 ± 22.590 | 138.671 ± 25.772 | **16.046 ± 5.202** | 65.583 ± 9.373 | 65.759 ± 7.171 |
| gm_queen5_5_3.wcsp | 3272.942 ± 358.176 | 2280.944 ± 478.358 | **1049.807 ± 316.772** | 2346.851 ± 523.020 | 1211.316 ± 492.536 |
| lm_batch_likelihood_brackets_4_4d | 32.673 ± 9.882 | 39.303 ± 7.707 | 19.821 ± 3.734 | **18.144 ± 3.085** | 36.043 ± 18.290 |
| lm_batch_likelihood_sentence_3_12d | 110.440 ± 12.879 | 133.198 ± 11.726 | **34.521 ± 2.411** | 69.411 ± 3.742 | 114.946 ± 52.612 |
| lm_batch_likelihood_sentence_4_4d | 22.778 ± 1.041 | 36.610 ± 9.441 | **19.415 ± 0.928** | 19.431 ± 4.674 | 42.690 ± 50.352 |
| nary_matmul_chain_64 | 0.054 ± 0.087 | **0.034 ± 0.001** | 0.036 ± 0.009 | 0.223 ± 0.055 | 0.255 ± 0.167 |
| str_matrix_chain_multiplication_100 | 13.736 ± 0.743 | 21.090 ± 7.617 | **5.954 ± 0.721** | 22.309 ± 8.065 | 23.180 ± 8.076 |
| str_mps_varying_inner_product_200 | 23.446 ± 0.891 | 31.253 ± 7.481 | **9.716 ± 1.363** | 27.307 ± 2.990 | 27.080 ± 5.610 |
| str_nw_mera_closed_120 | 2912.617 ± 881.711 | 2245.422 ± 221.929 | **383.917 ± 56.329** | 1766.672 ± 160.768 | 1893.686 ± 495.575 |
| str_nw_mera_open_26 | 1666.568 ± 254.189 | 1798.660 ± 585.125 | **291.363 ± 100.497** | 1381.582 ± 190.045 | 1380.762 ± 260.241 |
| tensornetwork_permutation_focus_step409_316 | 426.775 ± 103.029 | 365.352 ± 25.235 | 293.083 ± 40.005 | 463.978 ± 91.670 | **265.509 ± 52.128** |
| tensornetwork_permutation_light_415 | 371.037 ± 61.532 | 295.444 ± 56.611 | **247.176 ± 20.367** | 457.748 ± 70.906 | 272.734 ± 43.030 |

## Threads: 4

Source report: `data/results/mac-cpu/cpu/einsum/20261128_180552/report.md`.


- Suite: `cpu/einsum`
- Target profile: `mac-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/mac-cpu/cpu/einsum/20261128_180552/run.yaml`
- Timestamp: `2026-11-28T18:05:52.493977+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one suite run under `data/results/mac-cpu/cpu/einsum/20261128_180552`.

- tenferro-rs commit: `1ba9f33521691170c763dfce9b6c9bb56ca523c2`

### CPU Information

- Model: `Apple M1 (Virtual)`
- Vendor: `Apple`
- Logical CPUs: `3`
- Physical CPUs: `3`
- Sockets: `1`
- Cores per socket: `3`
- Threads per core: `1`
- NUMA nodes: `1`
- Performance levels: `Standard: 3 physical / 3 logical (L1i 128 KiB, L1d 64 KiB, L2 4 MiB, 3 CPUs/L2)`
- Python platform: `macOS-26.7.2-arm64-arm-64bit-Mach-O`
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

- Julia: version `1.13.4`, OMEinsum.jl `0.9.4`, BLAS provider `LBTConfig([ILP64] libopenblas64_.0.3.30.dylib)`, probe threads `4`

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

- `data/results/mac-cpu/cpu/einsum/20261128_180552/jax_cpu_t4_20261128_180552.log`
- `data/results/mac-cpu/cpu/einsum/20261128_180552/julia_omeinsum_t4_20261128_180552.log`
- `data/results/mac-cpu/cpu/einsum/20261128_180552/pytorch_cpu_t4_20261128_180552.log`
- `data/results/mac-cpu/cpu/einsum/20261128_180552/tenferro_eager_t4_20261128_180552.log`
- `data/results/mac-cpu/cpu/einsum/20261128_180552/tenferro_trace_t4_20261128_180552.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 5.274 ± 0.279 | 2.825 ± 0.284 | **0.988 ± 0.574** | 2.319 ± 1.148 | 240.753 ± 92.624 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.910 ± 0.142 | 0.530 ± 0.172 | **0.136 ± 0.006** | 0.815 ± 0.124 | 2.345 ± 1.802 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.217 ± 0.047 | **0.196 ± 0.037** | 0.389 ± 0.080 | 0.685 ± 0.263 | 0.642 ± 0.443 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.371 ± 0.049 | **0.190 ± 0.039** | 0.293 ± 0.149 | 0.418 ± 0.066 | 1.533 ± 3.752 |
| bin_elementwise_mul_2048x2048 | 2.737 ± 0.212 | **2.088 ± 0.156** | 2.996 ± 0.240 | 4.291 ± 0.556 | 2.983 ± 0.182 |
| bin_elementwise_mul_512x512 | 0.157 ± 0.089 | 0.090 ± 0.109 | 0.364 ± 0.080 | 0.938 ± 0.233 | **0.087 ± 0.024** |
| bin_matmul_1024 | 29.886 ± 2.942 | 27.095 ± 5.121 | **16.904 ± 1.146** | 28.173 ± 5.268 | 48.093 ± 6.532 |
| bin_matmul_256 | 0.539 ± 0.202 | 0.838 ± 0.420 | **0.133 ± 0.005** | 0.989 ± 0.145 | 3.759 ± 2.570 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.007 ± 0.002 | **0.005 ± 0.001** | 0.020 ± 0.005 | 0.088 ± 0.009 | 0.009 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.022 ± 0.001** | 0.024 ± 0.006 | 0.080 ± 0.003 | 0.193 ± 0.023 | 0.082 ± 0.013 |
| bin_omeinsum_matmul_10x10 | 0.013 ± 0.000 | **0.007 ± 0.000** | 0.017 ± 0.001 | 0.161 ± 0.014 | 0.033 ± 0.008 |
| bin_outer_product_4096 | 4.350 ± 2.701 | **3.072 ± 0.152** | 5.259 ± 0.423 | 3.418 ± 0.593 | 217.282 ± 7.987 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 55.263 ± 5.421 | 50.105 ± 6.616 | **11.923 ± 3.793** | 32.926 ± 2.562 | 44.138 ± 29.023 |
| gm_queen5_5_3.wcsp | 3492.775 ± 377.257 | 4588.229 ± 477.621 | **2890.481 ± 217.072** | 5240.170 ± 495.018 | 10292.290 ± 1235.419 |
| lm_batch_likelihood_brackets_4_4d | **18.788 ± 7.127** | 29.107 ± 2.868 | 28.008 ± 14.743 | 23.798 ± 3.310 | 107.517 ± 50.669 |
| lm_batch_likelihood_sentence_3_12d | 48.549 ± 10.447 | 54.549 ± 17.599 | **38.954 ± 11.408** | 39.448 ± 4.122 | 133.390 ± 35.072 |
| lm_batch_likelihood_sentence_4_4d | **21.424 ± 3.782** | 22.267 ± 4.506 | 30.436 ± 5.565 | 24.193 ± 1.027 | 100.885 ± 39.457 |
| nary_matmul_chain_64 | 0.063 ± 0.043 | 0.044 ± 0.008 | **0.034 ± 0.053** | 0.211 ± 0.114 | 0.276 ± 0.133 |
| str_matrix_chain_multiplication_100 | 12.697 ± 2.984 | 12.872 ± 11.212 | **7.238 ± 1.973** | 24.403 ± 7.926 | 273.210 ± 54.429 |
| str_mps_varying_inner_product_200 | 35.169 ± 9.363 | 23.137 ± 2.988 | **13.658 ± 6.108** | 32.020 ± 2.472 | 27.970 ± 19.337 |
| str_nw_mera_closed_120 | 1166.029 ± 232.104 | 1080.536 ± 107.946 | **396.331 ± 39.320** | 732.718 ± 116.102 | 1674.845 ± 364.547 |
| str_nw_mera_open_26 | 850.528 ± 109.737 | 757.093 ± 113.946 | **285.397 ± 26.289** | 594.007 ± 115.806 | 1074.862 ± 352.373 |
| tensornetwork_permutation_focus_step409_316 | **182.421 ± 17.946** | 192.941 ± 17.371 | 190.651 ± 11.366 | 301.533 ± 20.031 | 434.198 ± 109.521 |
| tensornetwork_permutation_light_415 | 178.883 ± 21.221 | **150.810 ± 13.252** | 162.102 ± 21.268 | 317.089 ± 48.467 | 410.007 ± 29.530 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 5.274 ± 0.279 | 2.825 ± 0.284 | **0.988 ± 0.574** | 2.319 ± 1.148 | 240.753 ± 92.624 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.910 ± 0.142 | 0.530 ± 0.172 | **0.136 ± 0.006** | 0.815 ± 0.124 | 2.345 ± 1.802 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.217 ± 0.047 | **0.196 ± 0.037** | 0.389 ± 0.080 | 0.685 ± 0.263 | 0.642 ± 0.443 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.371 ± 0.049 | **0.190 ± 0.039** | 0.293 ± 0.149 | 0.418 ± 0.066 | 1.533 ± 3.752 |
| bin_elementwise_mul_2048x2048 | 2.737 ± 0.212 | **2.088 ± 0.156** | 2.996 ± 0.240 | 4.291 ± 0.556 | 2.983 ± 0.182 |
| bin_elementwise_mul_512x512 | 0.157 ± 0.089 | 0.090 ± 0.109 | 0.364 ± 0.080 | 0.938 ± 0.233 | **0.087 ± 0.024** |
| bin_matmul_1024 | 29.886 ± 2.942 | 27.095 ± 5.121 | **16.904 ± 1.146** | 28.173 ± 5.268 | 48.093 ± 6.532 |
| bin_matmul_256 | 0.539 ± 0.202 | 0.838 ± 0.420 | **0.133 ± 0.005** | 0.989 ± 0.145 | 3.759 ± 2.570 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.007 ± 0.002 | **0.005 ± 0.001** | 0.020 ± 0.005 | 0.088 ± 0.009 | 0.009 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.022 ± 0.001** | 0.024 ± 0.006 | 0.080 ± 0.003 | 0.193 ± 0.023 | 0.082 ± 0.013 |
| bin_omeinsum_matmul_10x10 | 0.013 ± 0.000 | **0.007 ± 0.000** | 0.017 ± 0.001 | 0.161 ± 0.014 | 0.033 ± 0.008 |
| bin_outer_product_4096 | 4.350 ± 2.701 | **3.072 ± 0.152** | 5.259 ± 0.423 | 3.418 ± 0.593 | 217.282 ± 7.987 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 55.263 ± 5.421 | 50.105 ± 6.616 | **11.923 ± 3.793** | 32.926 ± 2.562 | 44.138 ± 29.023 |
| gm_queen5_5_3.wcsp | 1416.338 ± 140.637 | 1382.704 ± 154.503 | **649.323 ± 92.569** | 1025.138 ± 191.446 | 2324.985 ± 315.937 |
| lm_batch_likelihood_brackets_4_4d | 28.069 ± 3.790 | 36.616 ± 7.512 | 22.258 ± 4.819 | **22.189 ± 1.976** | 102.898 ± 45.651 |
| lm_batch_likelihood_sentence_3_12d | 48.126 ± 11.074 | 102.351 ± 9.748 | **33.419 ± 2.037** | 41.633 ± 3.309 | 119.817 ± 50.671 |
| lm_batch_likelihood_sentence_4_4d | **18.991 ± 5.506** | 37.806 ± 10.962 | 24.788 ± 4.295 | 21.943 ± 2.256 | 128.868 ± 65.477 |
| nary_matmul_chain_64 | 0.063 ± 0.043 | 0.044 ± 0.008 | **0.034 ± 0.053** | 0.211 ± 0.114 | 0.276 ± 0.133 |
| str_matrix_chain_multiplication_100 | 14.767 ± 4.746 | 22.194 ± 6.527 | **7.885 ± 2.011** | 24.431 ± 6.176 | 271.086 ± 79.914 |
| str_mps_varying_inner_product_200 | 27.045 ± 13.568 | 47.968 ± 3.918 | 19.783 ± 4.870 | 35.784 ± 2.856 | **14.644 ± 24.616** |
| str_nw_mera_closed_120 | 1181.272 ± 143.951 | 1171.177 ± 182.754 | **309.252 ± 26.021** | 666.730 ± 70.138 | 737.078 ± 90.419 |
| str_nw_mera_open_26 | 701.928 ± 91.220 | 896.544 ± 183.957 | **298.818 ± 36.525** | 617.745 ± 72.784 | 1123.374 ± 442.843 |
| tensornetwork_permutation_focus_step409_316 | **182.421 ± 17.946** | 192.941 ± 17.371 | 190.651 ± 11.366 | 301.533 ± 20.031 | 434.198 ± 109.521 |
| tensornetwork_permutation_light_415 | 178.883 ± 21.221 | **150.810 ± 13.252** | 162.102 ± 21.268 | 317.089 ± 48.467 | 410.007 ± 29.530 |
