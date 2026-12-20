# CPU Einsum Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`
- Benchmark commit: `1f535e1fbaf9c29d77b73435cefd6fab66887ddc`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261220_175322/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261220_175322/run.yaml`
- Timestamp: `2026-12-20T17:53:22.485619+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261220_175322`.

- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

### CPU Information

- Model: `AMD EPYC 9V74 80-Core Processor`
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

- `data/results/amd-cpu/cpu/einsum/20261220_175322/jax_cpu_t1_20261220_175322.log`
- `data/results/amd-cpu/cpu/einsum/20261220_175322/julia_omeinsum_t1_20261220_175322.log`
- `data/results/amd-cpu/cpu/einsum/20261220_175322/pytorch_cpu_t1_20261220_175322.log`
- `data/results/amd-cpu/cpu/einsum/20261220_175322/tenferro_eager_t1_20261220_175322.log`
- `data/results/amd-cpu/cpu/einsum/20261220_175322/tenferro_trace_t1_20261220_175322.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 2.423 ± 0.010 | **2.414 ± 0.013** | 3.609 ± 0.076 | 3.382 ± 0.127 | 8.020 ± 3.683 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.320 ± 0.013 | **0.315 ± 0.009** | 0.549 ± 0.010 | 0.614 ± 0.022 | 0.567 ± 0.132 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.629 ± 0.009 | 0.645 ± 0.009 | **0.116 ± 0.004** | 0.475 ± 0.041 | 1.529 ± 2.315 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.795 ± 0.044 | 0.631 ± 0.006 | **0.114 ± 0.012** | 0.447 ± 0.012 | 3.691 ± 4.774 |
| bin_elementwise_mul_2048x2048 | **1.724 ± 0.095** | 1.739 ± 0.224 | 14.209 ± 0.193 | 16.402 ± 0.852 | 17.151 ± 5.093 |
| bin_elementwise_mul_512x512 | **0.072 ± 0.014** | **0.072 ± 0.001** | 0.081 ± 0.002 | 0.222 ± 0.014 | 0.116 ± 0.040 |
| bin_matmul_1024 | 38.318 ± 0.860 | **38.159 ± 0.338** | 51.554 ± 0.447 | 47.463 ± 0.246 | 60.159 ± 11.865 |
| bin_matmul_256 | 0.600 ± 0.009 | **0.595 ± 0.010** | 1.230 ± 0.007 | 0.808 ± 0.039 | 1.086 ± 0.025 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.007 ± 0.000 | **0.004 ± 0.000** | 0.021 ± 0.001 | 0.127 ± 0.019 | 0.010 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.021 ± 0.001 | **0.019 ± 0.000** | 0.096 ± 0.011 | 0.161 ± 0.020 | 0.072 ± 0.022 |
| bin_omeinsum_matmul_10x10 | 0.009 ± 0.000 | **0.005 ± 0.000** | 0.019 ± 0.001 | 0.077 ± 0.022 | 0.018 ± 0.001 |
| bin_outer_product_4096 | 54.328 ± 0.702 | 54.476 ± 1.069 | **46.067 ± 2.633** | 47.223 ± 0.610 | 275.906 ± 36.727 |
| bin_permuted_r4_abcd_dbef_acef_d32 | **40.257 ± 0.338** | 41.002 ± 0.860 | 53.341 ± 0.259 | 49.706 ± 0.956 | 58.975 ± 5.975 |
| gm_queen5_5_3.wcsp | 6191.103 ± 141.284 | **5017.441 ± 48.141** | 5724.570 ± 68.838 | 5885.586 ± 56.369 | 8161.797 ± 124.837 |
| lm_batch_likelihood_brackets_4_4d | 19.521 ± 0.182 | 27.169 ± 2.369 | 26.210 ± 0.815 | **12.546 ± 3.370** | 28.278 ± 26.849 |
| lm_batch_likelihood_sentence_3_12d | **46.860 ± 2.040** | 108.649 ± 1.342 | 93.303 ± 1.610 | 81.640 ± 1.880 | 65.102 ± 2.612 |
| lm_batch_likelihood_sentence_4_4d | 22.645 ± 0.249 | 28.875 ± 0.384 | 28.023 ± 0.775 | **14.026 ± 0.437** | 22.342 ± 0.929 |
| nary_matmul_chain_64 | 0.029 ± 0.000 | **0.024 ± 0.004** | 0.050 ± 0.002 | 0.119 ± 0.006 | 0.060 ± 0.022 |
| str_matrix_chain_multiplication_100 | **8.763 ± 0.080** | 9.990 ± 0.304 | 15.244 ± 0.114 | 13.376 ± 0.676 | 15.219 ± 0.632 |
| str_mps_varying_inner_product_200 | **10.974 ± 0.120** | 12.381 ± 0.182 | 21.135 ± 0.351 | 20.525 ± 1.094 | 23.984 ± 1.511 |
| str_nw_mera_closed_120 | **1168.549 ± 13.849** | 1221.324 ± 6.451 | 1768.243 ± 23.011 | 1905.783 ± 32.768 | 1751.730 ± 27.132 |
| str_nw_mera_open_26 | **921.608 ± 5.185** | 1299.290 ± 23.593 | 1060.428 ± 11.431 | 1537.945 ± 18.059 | 1532.940 ± 20.053 |
| tensornetwork_permutation_focus_step409_316 | **266.564 ± 2.991** | 363.180 ± 6.092 | 725.951 ± 3.839 | 651.039 ± 10.757 | 502.557 ± 99.601 |
| tensornetwork_permutation_light_415 | **267.588 ± 3.884** | 315.745 ± 5.753 | 696.207 ± 3.623 | 705.316 ± 21.422 | 502.824 ± 26.290 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 2.423 ± 0.010 | **2.414 ± 0.013** | 3.609 ± 0.076 | 3.382 ± 0.127 | 8.020 ± 3.683 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.320 ± 0.013 | **0.315 ± 0.009** | 0.549 ± 0.010 | 0.614 ± 0.022 | 0.567 ± 0.132 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.629 ± 0.009 | 0.645 ± 0.009 | **0.116 ± 0.004** | 0.475 ± 0.041 | 1.529 ± 2.315 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.795 ± 0.044 | 0.631 ± 0.006 | **0.114 ± 0.012** | 0.447 ± 0.012 | 3.691 ± 4.774 |
| bin_elementwise_mul_2048x2048 | **1.724 ± 0.095** | 1.739 ± 0.224 | 14.209 ± 0.193 | 16.402 ± 0.852 | 17.151 ± 5.093 |
| bin_elementwise_mul_512x512 | **0.072 ± 0.014** | **0.072 ± 0.001** | 0.081 ± 0.002 | 0.222 ± 0.014 | 0.116 ± 0.040 |
| bin_matmul_1024 | 38.318 ± 0.860 | **38.159 ± 0.338** | 51.554 ± 0.447 | 47.463 ± 0.246 | 60.159 ± 11.865 |
| bin_matmul_256 | 0.600 ± 0.009 | **0.595 ± 0.010** | 1.230 ± 0.007 | 0.808 ± 0.039 | 1.086 ± 0.025 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.007 ± 0.000 | **0.004 ± 0.000** | 0.021 ± 0.001 | 0.127 ± 0.019 | 0.010 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.021 ± 0.001 | **0.019 ± 0.000** | 0.096 ± 0.011 | 0.161 ± 0.020 | 0.072 ± 0.022 |
| bin_omeinsum_matmul_10x10 | 0.009 ± 0.000 | **0.005 ± 0.000** | 0.019 ± 0.001 | 0.077 ± 0.022 | 0.018 ± 0.001 |
| bin_outer_product_4096 | 54.328 ± 0.702 | 54.476 ± 1.069 | **46.067 ± 2.633** | 47.223 ± 0.610 | 275.906 ± 36.727 |
| bin_permuted_r4_abcd_dbef_acef_d32 | **40.257 ± 0.338** | 41.002 ± 0.860 | 53.341 ± 0.259 | 49.706 ± 0.956 | 58.975 ± 5.975 |
| gm_queen5_5_3.wcsp | **1927.785 ± 25.472** | 1998.779 ± 12.856 | 2442.144 ± 87.479 | 2204.555 ± 32.187 | 3007.501 ± 111.532 |
| lm_batch_likelihood_brackets_4_4d | 20.658 ± 0.201 | 24.502 ± 0.706 | 27.980 ± 0.668 | **13.416 ± 0.463** | 23.850 ± 10.775 |
| lm_batch_likelihood_sentence_3_12d | **49.028 ± 0.980** | 105.879 ± 0.767 | 58.547 ± 0.803 | 55.528 ± 1.506 | 76.187 ± 38.356 |
| lm_batch_likelihood_sentence_4_4d | 20.217 ± 0.216 | 27.102 ± 0.445 | 30.430 ± 1.043 | **13.406 ± 0.450** | 22.910 ± 10.887 |
| nary_matmul_chain_64 | 0.029 ± 0.000 | **0.024 ± 0.004** | 0.050 ± 0.002 | 0.119 ± 0.006 | 0.060 ± 0.022 |
| str_matrix_chain_multiplication_100 | **10.559 ± 0.335** | 10.942 ± 0.116 | 15.148 ± 0.140 | 13.348 ± 0.445 | 15.190 ± 0.729 |
| str_mps_varying_inner_product_200 | **13.248 ± 0.098** | 13.802 ± 0.200 | 20.112 ± 0.268 | 23.685 ± 0.450 | 21.287 ± 8.759 |
| str_nw_mera_closed_120 | 1133.466 ± 5.362 | **1086.812 ± 27.733** | 1349.720 ± 9.429 | 1497.389 ± 18.979 | 1400.724 ± 30.110 |
| str_nw_mera_open_26 | **942.425 ± 13.056** | 1302.821 ± 22.514 | 1101.215 ± 11.915 | 1594.071 ± 20.327 | 1513.265 ± 30.419 |
| tensornetwork_permutation_focus_step409_316 | **266.564 ± 2.991** | 363.180 ± 6.092 | 725.951 ± 3.839 | 651.039 ± 10.757 | 502.557 ± 99.601 |
| tensornetwork_permutation_light_415 | **267.588 ± 3.884** | 315.745 ± 5.753 | 696.207 ± 3.623 | 705.316 ± 21.422 | 502.824 ± 26.290 |

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261220_182855/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261220_182855/run.yaml`
- Timestamp: `2026-12-20T18:28:55.778867+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261220_182855`.

- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

### CPU Information

- Model: `AMD EPYC 9V74 80-Core Processor`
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

- `data/results/amd-cpu/cpu/einsum/20261220_182855/jax_cpu_t4_20261220_182855.log`
- `data/results/amd-cpu/cpu/einsum/20261220_182855/julia_omeinsum_t4_20261220_182855.log`
- `data/results/amd-cpu/cpu/einsum/20261220_182855/pytorch_cpu_t4_20261220_182855.log`
- `data/results/amd-cpu/cpu/einsum/20261220_182855/tenferro_eager_t4_20261220_182855.log`
- `data/results/amd-cpu/cpu/einsum/20261220_182855/tenferro_trace_t4_20261220_182855.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.281 ± 0.041 | **1.267 ± 0.010** | 2.709 ± 2.776 | 2.472 ± 0.614 | 10.782 ± 1.654 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.207 ± 0.019 | **0.198 ± 0.006** | 0.292 ± 0.013 | 0.568 ± 0.016 | 0.592 ± 0.156 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.251 ± 0.011 | 0.248 ± 0.011 | **0.079 ± 0.004** | 0.468 ± 0.020 | 2.889 ± 1.379 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.264 ± 0.015 | 0.247 ± 0.011 | **0.080 ± 0.020** | 0.466 ± 0.008 | 6.035 ± 5.300 |
| bin_elementwise_mul_2048x2048 | 0.768 ± 0.073 | **0.753 ± 0.112** | 5.362 ± 0.185 | 8.794 ± 0.518 | 17.288 ± 0.884 |
| bin_elementwise_mul_512x512 | 0.059 ± 0.002 | **0.054 ± 0.005** | 0.062 ± 0.015 | 0.231 ± 0.015 | 0.125 ± 0.912 |
| bin_matmul_1024 | 18.847 ± 0.062 | **18.811 ± 0.062** | 31.033 ± 0.330 | 26.854 ± 0.759 | 38.390 ± 16.585 |
| bin_matmul_256 | 0.316 ± 0.011 | **0.309 ± 0.011** | 0.826 ± 0.006 | 0.626 ± 0.029 | 0.710 ± 0.033 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.010 ± 0.000 | **0.006 ± 0.000** | 0.029 ± 0.002 | 0.129 ± 0.019 | 0.010 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.034 ± 0.002 | **0.032 ± 0.001** | 0.138 ± 0.015 | 0.187 ± 0.026 | 0.035 ± 0.002 |
| bin_omeinsum_matmul_10x10 | 0.021 ± 0.000 | **0.016 ± 0.000** | 0.031 ± 0.015 | 0.082 ± 0.021 | 0.020 ± 0.006 |
| bin_outer_product_4096 | 18.310 ± 0.605 | 17.815 ± 0.333 | **15.625 ± 0.417** | 25.909 ± 2.351 | 255.779 ± 29.689 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 20.311 ± 0.132 | **19.867 ± 0.125** | 26.674 ± 2.330 | 29.351 ± 1.195 | 35.916 ± 7.912 |
| gm_queen5_5_3.wcsp | 2817.473 ± 29.071 | 3203.125 ± 96.241 | **2404.483 ± 47.204** | 3833.959 ± 91.711 | 7528.884 ± 74.435 |
| lm_batch_likelihood_brackets_4_4d | **11.531 ± 0.581** | 15.962 ± 0.099 | 13.064 ± 0.311 | 18.292 ± 1.103 | 30.671 ± 12.957 |
| lm_batch_likelihood_sentence_3_12d | **22.861 ± 0.465** | 47.389 ± 0.890 | 30.396 ± 1.387 | 40.545 ± 5.553 | 65.040 ± 23.625 |
| lm_batch_likelihood_sentence_4_4d | **12.915 ± 0.208** | 17.442 ± 0.161 | 13.784 ± 0.478 | 18.707 ± 0.486 | 23.408 ± 10.575 |
| nary_matmul_chain_64 | 0.038 ± 0.006 | **0.036 ± 0.000** | 0.066 ± 0.003 | 0.119 ± 0.059 | 0.104 ± 0.035 |
| str_matrix_chain_multiplication_100 | **4.851 ± 0.130** | 6.216 ± 0.263 | 9.435 ± 0.055 | 12.813 ± 0.565 | 12.146 ± 1.151 |
| str_mps_varying_inner_product_200 | **10.443 ± 0.551** | 12.090 ± 0.084 | 21.786 ± 0.273 | 25.594 ± 0.652 | 29.540 ± 12.709 |
| str_nw_mera_closed_120 | **566.712 ± 10.838** | 620.006 ± 17.138 | 835.029 ± 14.995 | 921.651 ± 25.139 | 1117.893 ± 48.265 |
| str_nw_mera_open_26 | **511.054 ± 15.486** | 626.814 ± 15.332 | 513.915 ± 10.918 | 770.208 ± 24.433 | 1153.638 ± 34.997 |
| tensornetwork_permutation_focus_step409_316 | **148.903 ± 1.369** | 181.304 ± 3.798 | 296.265 ± 14.562 | 379.574 ± 10.068 | 471.779 ± 9.608 |
| tensornetwork_permutation_light_415 | 167.073 ± 1.654 | **137.427 ± 2.803** | 290.301 ± 8.929 | 394.110 ± 17.267 | 466.356 ± 44.217 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.281 ± 0.041 | **1.267 ± 0.010** | 2.709 ± 2.776 | 2.472 ± 0.614 | 10.782 ± 1.654 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.207 ± 0.019 | **0.198 ± 0.006** | 0.292 ± 0.013 | 0.568 ± 0.016 | 0.592 ± 0.156 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.251 ± 0.011 | 0.248 ± 0.011 | **0.079 ± 0.004** | 0.468 ± 0.020 | 2.889 ± 1.379 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.264 ± 0.015 | 0.247 ± 0.011 | **0.080 ± 0.020** | 0.466 ± 0.008 | 6.035 ± 5.300 |
| bin_elementwise_mul_2048x2048 | 0.768 ± 0.073 | **0.753 ± 0.112** | 5.362 ± 0.185 | 8.794 ± 0.518 | 17.288 ± 0.884 |
| bin_elementwise_mul_512x512 | 0.059 ± 0.002 | **0.054 ± 0.005** | 0.062 ± 0.015 | 0.231 ± 0.015 | 0.125 ± 0.912 |
| bin_matmul_1024 | 18.847 ± 0.062 | **18.811 ± 0.062** | 31.033 ± 0.330 | 26.854 ± 0.759 | 38.390 ± 16.585 |
| bin_matmul_256 | 0.316 ± 0.011 | **0.309 ± 0.011** | 0.826 ± 0.006 | 0.626 ± 0.029 | 0.710 ± 0.033 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.010 ± 0.000 | **0.006 ± 0.000** | 0.029 ± 0.002 | 0.129 ± 0.019 | 0.010 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.034 ± 0.002 | **0.032 ± 0.001** | 0.138 ± 0.015 | 0.187 ± 0.026 | 0.035 ± 0.002 |
| bin_omeinsum_matmul_10x10 | 0.021 ± 0.000 | **0.016 ± 0.000** | 0.031 ± 0.015 | 0.082 ± 0.021 | 0.020 ± 0.006 |
| bin_outer_product_4096 | 18.310 ± 0.605 | 17.815 ± 0.333 | **15.625 ± 0.417** | 25.909 ± 2.351 | 255.779 ± 29.689 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 20.311 ± 0.132 | **19.867 ± 0.125** | 26.674 ± 2.330 | 29.351 ± 1.195 | 35.916 ± 7.912 |
| gm_queen5_5_3.wcsp | **864.493 ± 15.734** | 932.461 ± 8.274 | 1056.479 ± 20.345 | 1507.421 ± 41.368 | 2686.599 ± 41.525 |
| lm_batch_likelihood_brackets_4_4d | **12.220 ± 0.174** | 15.264 ± 0.084 | 13.934 ± 0.274 | 18.636 ± 1.433 | 29.005 ± 31.728 |
| lm_batch_likelihood_sentence_3_12d | **24.257 ± 0.384** | 49.899 ± 0.542 | 29.561 ± 0.837 | 54.966 ± 11.354 | 72.641 ± 37.061 |
| lm_batch_likelihood_sentence_4_4d | **11.347 ± 0.266** | 16.365 ± 0.164 | 14.749 ± 0.311 | 18.900 ± 1.081 | 33.103 ± 11.410 |
| nary_matmul_chain_64 | 0.038 ± 0.006 | **0.036 ± 0.000** | 0.066 ± 0.003 | 0.119 ± 0.059 | 0.104 ± 0.035 |
| str_matrix_chain_multiplication_100 | **5.865 ± 0.302** | 6.740 ± 0.166 | 9.678 ± 0.151 | 12.856 ± 0.739 | 12.541 ± 0.548 |
| str_mps_varying_inner_product_200 | **13.230 ± 0.144** | 14.691 ± 0.206 | 25.211 ± 0.587 | 27.677 ± 0.304 | 22.250 ± 4.474 |
| str_nw_mera_closed_120 | 614.987 ± 10.928 | **572.951 ± 14.513** | 677.804 ± 6.210 | 758.595 ± 45.248 | 895.268 ± 51.761 |
| str_nw_mera_open_26 | **517.801 ± 13.078** | 646.525 ± 10.833 | 528.171 ± 11.203 | 821.424 ± 38.698 | 1101.620 ± 49.346 |
| tensornetwork_permutation_focus_step409_316 | **148.903 ± 1.369** | 181.304 ± 3.798 | 296.265 ± 14.562 | 379.574 ± 10.068 | 471.779 ± 9.608 |
| tensornetwork_permutation_light_415 | 167.073 ± 1.654 | **137.427 ± 2.803** | 290.301 ± 8.929 | 394.110 ± 17.267 | 466.356 ± 44.217 |
