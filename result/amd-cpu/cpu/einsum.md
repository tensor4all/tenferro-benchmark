# CPU Einsum Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`
- Benchmark commit: `f75b8a58b141218e7c651e203b94ff6544d1441b`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261228_175307/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261228_175307/run.yaml`
- Timestamp: `2026-12-28T17:53:07.659116+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261228_175307`.

- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`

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

- `data/results/amd-cpu/cpu/einsum/20261228_175307/jax_cpu_t1_20261228_175307.log`
- `data/results/amd-cpu/cpu/einsum/20261228_175307/julia_omeinsum_t1_20261228_175307.log`
- `data/results/amd-cpu/cpu/einsum/20261228_175307/pytorch_cpu_t1_20261228_175307.log`
- `data/results/amd-cpu/cpu/einsum/20261228_175307/tenferro_eager_t1_20261228_175307.log`
- `data/results/amd-cpu/cpu/einsum/20261228_175307/tenferro_trace_t1_20261228_175307.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 2.430 ± 0.009 | **2.425 ± 0.017** | 3.953 ± 0.340 | 3.641 ± 0.143 | 9.046 ± 3.889 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.324 ± 0.009 | **0.318 ± 0.009** | 0.547 ± 0.009 | 0.623 ± 0.030 | 0.617 ± 1.080 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.529 ± 0.008 | 0.505 ± 0.010 | **0.120 ± 0.009** | 0.485 ± 0.017 | 2.845 ± 2.358 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.829 ± 0.015 | 0.512 ± 0.020 | **0.131 ± 0.007** | 0.447 ± 0.012 | 5.759 ± 6.368 |
| bin_elementwise_mul_2048x2048 | 2.258 ± 0.086 | **1.996 ± 0.064** | 14.401 ± 0.389 | 17.137 ± 0.972 | 17.000 ± 5.526 |
| bin_elementwise_mul_512x512 | 0.077 ± 0.001 | **0.071 ± 0.001** | 0.081 ± 0.005 | 0.220 ± 0.014 | 0.117 ± 0.862 |
| bin_matmul_1024 | **38.583 ± 0.214** | 38.803 ± 0.150 | 52.785 ± 0.411 | 47.696 ± 0.217 | 59.784 ± 8.412 |
| bin_matmul_256 | 0.606 ± 0.010 | **0.597 ± 0.009** | 1.239 ± 0.010 | 0.816 ± 0.038 | 1.155 ± 0.097 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.010 ± 0.000 | **0.006 ± 0.000** | 0.020 ± 0.002 | 0.123 ± 0.022 | 0.010 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.027 ± 0.002 | **0.020 ± 0.001** | 0.094 ± 0.009 | 0.168 ± 0.022 | 0.037 ± 0.002 |
| bin_omeinsum_matmul_10x10 | 0.012 ± 0.000 | **0.005 ± 0.000** | 0.030 ± 0.011 | 0.075 ± 0.017 | 0.018 ± 0.001 |
| bin_outer_product_4096 | 53.528 ± 0.892 | 53.929 ± 1.534 | **45.279 ± 0.733** | 48.360 ± 1.309 | 269.043 ± 45.519 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 43.368 ± 0.353 | **43.105 ± 0.182** | 55.724 ± 3.866 | 50.955 ± 0.466 | 53.419 ± 9.752 |
| gm_queen5_5_3.wcsp | 6374.832 ± 157.468 | **5439.375 ± 113.652** | 5770.805 ± 46.989 | 6068.872 ± 58.658 | 8350.629 ± 81.732 |
| lm_batch_likelihood_brackets_4_4d | 23.327 ± 0.347 | 29.861 ± 0.353 | 26.835 ± 0.755 | **13.055 ± 0.571** | 24.912 ± 27.664 |
| lm_batch_likelihood_sentence_3_12d | **50.290 ± 0.581** | 70.964 ± 5.907 | 98.861 ± 1.391 | 86.163 ± 0.508 | 67.192 ± 15.066 |
| lm_batch_likelihood_sentence_4_4d | 25.665 ± 0.599 | 32.386 ± 0.740 | 29.023 ± 1.060 | **14.619 ± 0.406** | 29.114 ± 19.697 |
| nary_matmul_chain_64 | 0.031 ± 0.001 | **0.024 ± 0.000** | 0.050 ± 0.024 | 0.116 ± 0.008 | 0.060 ± 0.040 |
| str_matrix_chain_multiplication_100 | **9.695 ± 0.149** | 10.833 ± 0.129 | 15.455 ± 0.074 | 15.781 ± 2.457 | 15.295 ± 0.446 |
| str_mps_varying_inner_product_200 | **13.780 ± 0.131** | 14.240 ± 0.107 | 21.844 ± 0.122 | 20.797 ± 2.712 | 25.574 ± 1.892 |
| str_nw_mera_closed_120 | **1191.705 ± 12.734** | 1257.698 ± 13.147 | 1780.834 ± 12.059 | 1899.056 ± 15.317 | 1721.838 ± 58.817 |
| str_nw_mera_open_26 | **947.340 ± 11.220** | 1299.044 ± 24.578 | 1100.903 ± 9.862 | 1561.564 ± 13.506 | 1493.031 ± 27.807 |
| tensornetwork_permutation_focus_step409_316 | **269.563 ± 2.351** | 390.920 ± 26.167 | 757.172 ± 3.222 | 684.176 ± 18.700 | 507.092 ± 39.191 |
| tensornetwork_permutation_light_415 | **271.108 ± 1.382** | 329.074 ± 9.370 | 746.306 ± 21.986 | 723.793 ± 21.125 | 505.287 ± 4.438 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 2.430 ± 0.009 | **2.425 ± 0.017** | 3.953 ± 0.340 | 3.641 ± 0.143 | 9.046 ± 3.889 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.324 ± 0.009 | **0.318 ± 0.009** | 0.547 ± 0.009 | 0.623 ± 0.030 | 0.617 ± 1.080 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.529 ± 0.008 | 0.505 ± 0.010 | **0.120 ± 0.009** | 0.485 ± 0.017 | 2.845 ± 2.358 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.829 ± 0.015 | 0.512 ± 0.020 | **0.131 ± 0.007** | 0.447 ± 0.012 | 5.759 ± 6.368 |
| bin_elementwise_mul_2048x2048 | 2.258 ± 0.086 | **1.996 ± 0.064** | 14.401 ± 0.389 | 17.137 ± 0.972 | 17.000 ± 5.526 |
| bin_elementwise_mul_512x512 | 0.077 ± 0.001 | **0.071 ± 0.001** | 0.081 ± 0.005 | 0.220 ± 0.014 | 0.117 ± 0.862 |
| bin_matmul_1024 | **38.583 ± 0.214** | 38.803 ± 0.150 | 52.785 ± 0.411 | 47.696 ± 0.217 | 59.784 ± 8.412 |
| bin_matmul_256 | 0.606 ± 0.010 | **0.597 ± 0.009** | 1.239 ± 0.010 | 0.816 ± 0.038 | 1.155 ± 0.097 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.010 ± 0.000 | **0.006 ± 0.000** | 0.020 ± 0.002 | 0.123 ± 0.022 | 0.010 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.027 ± 0.002 | **0.020 ± 0.001** | 0.094 ± 0.009 | 0.168 ± 0.022 | 0.037 ± 0.002 |
| bin_omeinsum_matmul_10x10 | 0.012 ± 0.000 | **0.005 ± 0.000** | 0.030 ± 0.011 | 0.075 ± 0.017 | 0.018 ± 0.001 |
| bin_outer_product_4096 | 53.528 ± 0.892 | 53.929 ± 1.534 | **45.279 ± 0.733** | 48.360 ± 1.309 | 269.043 ± 45.519 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 43.368 ± 0.353 | **43.105 ± 0.182** | 55.724 ± 3.866 | 50.955 ± 0.466 | 53.419 ± 9.752 |
| gm_queen5_5_3.wcsp | **1941.819 ± 46.462** | 2060.220 ± 15.891 | 2602.122 ± 78.236 | 2276.454 ± 40.446 | 2980.395 ± 81.892 |
| lm_batch_likelihood_brackets_4_4d | 22.479 ± 0.843 | 26.315 ± 0.230 | 28.656 ± 1.057 | **14.160 ± 0.810** | 23.015 ± 38.532 |
| lm_batch_likelihood_sentence_3_12d | **51.451 ± 0.723** | 82.675 ± 1.678 | 60.911 ± 0.580 | 83.398 ± 1.821 | 82.965 ± 33.261 |
| lm_batch_likelihood_sentence_4_4d | 21.609 ± 1.046 | 29.346 ± 0.677 | 30.050 ± 0.412 | **14.055 ± 1.373** | 22.567 ± 38.173 |
| nary_matmul_chain_64 | 0.031 ± 0.001 | **0.024 ± 0.000** | 0.050 ± 0.024 | 0.116 ± 0.008 | 0.060 ± 0.040 |
| str_matrix_chain_multiplication_100 | **9.289 ± 0.149** | 11.391 ± 0.230 | 15.368 ± 0.105 | 14.675 ± 3.164 | 15.675 ± 0.968 |
| str_mps_varying_inner_product_200 | **13.215 ± 0.146** | 14.528 ± 0.228 | 20.550 ± 0.183 | 24.681 ± 3.941 | 20.904 ± 1.583 |
| str_nw_mera_closed_120 | 1159.493 ± 27.528 | **1108.035 ± 21.271** | 1405.145 ± 6.853 | 1530.235 ± 32.576 | 1418.229 ± 29.180 |
| str_nw_mera_open_26 | **960.444 ± 12.150** | 1322.776 ± 10.311 | 1117.926 ± 21.011 | 1635.090 ± 32.493 | 1533.401 ± 96.271 |
| tensornetwork_permutation_focus_step409_316 | **269.563 ± 2.351** | 390.920 ± 26.167 | 757.172 ± 3.222 | 684.176 ± 18.700 | 507.092 ± 39.191 |
| tensornetwork_permutation_light_415 | **271.108 ± 1.382** | 329.074 ± 9.370 | 746.306 ± 21.986 | 723.793 ± 21.125 | 505.287 ± 4.438 |

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261228_183110/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261228_183110/run.yaml`
- Timestamp: `2026-12-28T18:31:10.487076+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261228_183110`.

- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`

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

- `data/results/amd-cpu/cpu/einsum/20261228_183110/jax_cpu_t4_20261228_183110.log`
- `data/results/amd-cpu/cpu/einsum/20261228_183110/julia_omeinsum_t4_20261228_183110.log`
- `data/results/amd-cpu/cpu/einsum/20261228_183110/pytorch_cpu_t4_20261228_183110.log`
- `data/results/amd-cpu/cpu/einsum/20261228_183110/tenferro_eager_t4_20261228_183110.log`
- `data/results/amd-cpu/cpu/einsum/20261228_183110/tenferro_trace_t4_20261228_183110.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.279 ± 0.023 | **1.271 ± 0.016** | 2.226 ± 2.804 | 2.526 ± 0.640 | 8.159 ± 7.020 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.212 ± 0.001 | **0.202 ± 0.001** | 0.303 ± 0.051 | 0.627 ± 0.024 | 0.608 ± 0.356 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.253 ± 0.010 | 0.247 ± 0.010 | **0.078 ± 0.021** | 0.353 ± 0.014 | 2.186 ± 2.414 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.253 ± 0.012 | 0.249 ± 0.011 | **0.078 ± 0.012** | 0.360 ± 0.025 | 4.733 ± 5.246 |
| bin_elementwise_mul_2048x2048 | 0.868 ± 0.101 | **0.866 ± 0.075** | 5.801 ± 0.255 | 9.123 ± 0.174 | 17.755 ± 4.550 |
| bin_elementwise_mul_512x512 | 0.061 ± 0.004 | **0.053 ± 0.002** | 0.069 ± 0.014 | 0.228 ± 0.036 | 0.123 ± 0.887 |
| bin_matmul_1024 | **18.875 ± 0.076** | 18.980 ± 0.049 | 32.527 ± 0.522 | 27.258 ± 0.538 | 37.489 ± 7.968 |
| bin_matmul_256 | 0.318 ± 0.011 | **0.309 ± 0.012** | 0.835 ± 0.014 | 0.619 ± 0.030 | 0.714 ± 0.011 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.013 ± 0.001 | **0.006 ± 0.000** | 0.029 ± 0.003 | 0.125 ± 0.017 | 0.010 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.047 ± 0.001 | 0.039 ± 0.001 | 0.154 ± 0.015 | 0.182 ± 0.014 | **0.037 ± 0.004** |
| bin_omeinsum_matmul_10x10 | 0.025 ± 0.000 | **0.016 ± 0.000** | 0.028 ± 0.001 | 0.077 ± 0.022 | 0.019 ± 0.002 |
| bin_outer_product_4096 | 19.121 ± 0.483 | 19.295 ± 0.285 | **15.591 ± 0.468** | 25.096 ± 2.507 | 257.845 ± 30.969 |
| bin_permuted_r4_abcd_dbef_acef_d32 | **20.500 ± 0.441** | 20.741 ± 0.088 | 28.004 ± 0.549 | 29.511 ± 0.832 | 33.146 ± 9.685 |
| gm_queen5_5_3.wcsp | 2968.733 ± 50.811 | 3330.668 ± 42.696 | **2444.708 ± 44.875** | 4056.773 ± 82.718 | 7570.657 ± 196.297 |
| lm_batch_likelihood_brackets_4_4d | 13.236 ± 0.302 | 17.018 ± 0.513 | **12.969 ± 0.139** | 19.733 ± 1.308 | 32.978 ± 21.157 |
| lm_batch_likelihood_sentence_3_12d | **24.477 ± 0.442** | 36.391 ± 4.105 | 48.779 ± 1.125 | 48.984 ± 4.798 | 69.568 ± 11.545 |
| lm_batch_likelihood_sentence_4_4d | 14.343 ± 0.390 | 18.203 ± 1.164 | **14.161 ± 0.482** | 19.945 ± 1.204 | 32.356 ± 15.525 |
| nary_matmul_chain_64 | 0.038 ± 0.001 | **0.036 ± 0.000** | 0.066 ± 0.003 | 0.119 ± 0.022 | 0.113 ± 0.047 |
| str_matrix_chain_multiplication_100 | **5.560 ± 0.125** | 7.166 ± 0.135 | 9.483 ± 0.160 | 13.290 ± 0.422 | 12.665 ± 1.225 |
| str_mps_varying_inner_product_200 | **11.135 ± 0.072** | 12.642 ± 0.096 | 21.648 ± 0.366 | 25.951 ± 0.566 | 25.056 ± 2.174 |
| str_nw_mera_closed_120 | **576.312 ± 11.373** | 623.057 ± 18.446 | 852.208 ± 14.245 | 939.394 ± 24.194 | 1089.877 ± 49.498 |
| str_nw_mera_open_26 | **510.282 ± 7.163** | 649.724 ± 14.908 | 527.754 ± 13.492 | 791.783 ± 25.708 | 1148.974 ± 33.958 |
| tensornetwork_permutation_focus_step409_316 | **149.147 ± 0.896** | 187.282 ± 6.061 | 299.130 ± 14.781 | 391.857 ± 20.974 | 445.862 ± 30.080 |
| tensornetwork_permutation_light_415 | 166.954 ± 0.862 | **136.459 ± 3.116** | 294.307 ± 9.028 | 412.305 ± 23.499 | 468.845 ± 32.791 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.279 ± 0.023 | **1.271 ± 0.016** | 2.226 ± 2.804 | 2.526 ± 0.640 | 8.159 ± 7.020 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.212 ± 0.001 | **0.202 ± 0.001** | 0.303 ± 0.051 | 0.627 ± 0.024 | 0.608 ± 0.356 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.253 ± 0.010 | 0.247 ± 0.010 | **0.078 ± 0.021** | 0.353 ± 0.014 | 2.186 ± 2.414 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.253 ± 0.012 | 0.249 ± 0.011 | **0.078 ± 0.012** | 0.360 ± 0.025 | 4.733 ± 5.246 |
| bin_elementwise_mul_2048x2048 | 0.868 ± 0.101 | **0.866 ± 0.075** | 5.801 ± 0.255 | 9.123 ± 0.174 | 17.755 ± 4.550 |
| bin_elementwise_mul_512x512 | 0.061 ± 0.004 | **0.053 ± 0.002** | 0.069 ± 0.014 | 0.228 ± 0.036 | 0.123 ± 0.887 |
| bin_matmul_1024 | **18.875 ± 0.076** | 18.980 ± 0.049 | 32.527 ± 0.522 | 27.258 ± 0.538 | 37.489 ± 7.968 |
| bin_matmul_256 | 0.318 ± 0.011 | **0.309 ± 0.012** | 0.835 ± 0.014 | 0.619 ± 0.030 | 0.714 ± 0.011 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.013 ± 0.001 | **0.006 ± 0.000** | 0.029 ± 0.003 | 0.125 ± 0.017 | 0.010 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.047 ± 0.001 | 0.039 ± 0.001 | 0.154 ± 0.015 | 0.182 ± 0.014 | **0.037 ± 0.004** |
| bin_omeinsum_matmul_10x10 | 0.025 ± 0.000 | **0.016 ± 0.000** | 0.028 ± 0.001 | 0.077 ± 0.022 | 0.019 ± 0.002 |
| bin_outer_product_4096 | 19.121 ± 0.483 | 19.295 ± 0.285 | **15.591 ± 0.468** | 25.096 ± 2.507 | 257.845 ± 30.969 |
| bin_permuted_r4_abcd_dbef_acef_d32 | **20.500 ± 0.441** | 20.741 ± 0.088 | 28.004 ± 0.549 | 29.511 ± 0.832 | 33.146 ± 9.685 |
| gm_queen5_5_3.wcsp | **876.687 ± 22.110** | 941.435 ± 9.451 | 1079.179 ± 8.558 | 1503.768 ± 49.496 | 2706.295 ± 52.411 |
| lm_batch_likelihood_brackets_4_4d | **12.945 ± 0.074** | 16.034 ± 0.178 | 14.005 ± 0.073 | 18.106 ± 0.667 | 27.332 ± 1.201 |
| lm_batch_likelihood_sentence_3_12d | **24.589 ± 1.266** | 41.065 ± 0.403 | 52.822 ± 4.124 | 41.470 ± 1.677 | 78.793 ± 43.478 |
| lm_batch_likelihood_sentence_4_4d | **12.088 ± 0.147** | 17.087 ± 0.285 | 14.863 ± 0.118 | 19.359 ± 1.122 | 31.410 ± 9.382 |
| nary_matmul_chain_64 | 0.038 ± 0.001 | **0.036 ± 0.000** | 0.066 ± 0.003 | 0.119 ± 0.022 | 0.113 ± 0.047 |
| str_matrix_chain_multiplication_100 | **5.874 ± 0.103** | 6.903 ± 0.183 | 9.833 ± 0.117 | 13.293 ± 0.973 | 12.380 ± 1.135 |
| str_mps_varying_inner_product_200 | **13.817 ± 0.149** | 14.621 ± 0.317 | 25.300 ± 0.368 | 27.563 ± 0.538 | 21.653 ± 1.116 |
| str_nw_mera_closed_120 | 616.939 ± 9.685 | **581.375 ± 12.316** | 679.688 ± 12.892 | 756.796 ± 22.450 | 846.335 ± 37.585 |
| str_nw_mera_open_26 | **515.827 ± 8.506** | 650.229 ± 8.714 | 534.264 ± 11.046 | 796.415 ± 12.953 | 1065.678 ± 56.677 |
| tensornetwork_permutation_focus_step409_316 | **149.147 ± 0.896** | 187.282 ± 6.061 | 299.130 ± 14.781 | 391.857 ± 20.974 | 445.862 ± 30.080 |
| tensornetwork_permutation_light_415 | 166.954 ± 0.862 | **136.459 ± 3.116** | 294.307 ± 9.028 | 412.305 ± 23.499 | 468.845 ± 32.791 |
