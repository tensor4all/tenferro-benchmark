# CPU Einsum Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`
- Benchmark commit: `0dac353b0db59206806053f2fd3a37b1fe8c891b`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261209_175249/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261209_175249/run.yaml`
- Timestamp: `2026-12-09T17:52:49.947299+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261209_175249`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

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

- `data/results/amd-cpu/cpu/einsum/20261209_175249/jax_cpu_t1_20261209_175249.log`
- `data/results/amd-cpu/cpu/einsum/20261209_175249/julia_omeinsum_t1_20261209_175249.log`
- `data/results/amd-cpu/cpu/einsum/20261209_175249/pytorch_cpu_t1_20261209_175249.log`
- `data/results/amd-cpu/cpu/einsum/20261209_175249/tenferro_eager_t1_20261209_175249.log`
- `data/results/amd-cpu/cpu/einsum/20261209_175249/tenferro_trace_t1_20261209_175249.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 3.151 ± 0.115 | **2.417 ± 0.013** | 3.532 ± 0.037 | 3.723 ± 0.113 | 8.326 ± 3.972 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.409 ± 0.016 | **0.316 ± 0.011** | 0.555 ± 0.012 | 0.576 ± 0.010 | 0.560 ± 1.093 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.641 ± 0.021 | 0.627 ± 0.009 | **0.121 ± 0.008** | 0.454 ± 0.010 | 2.296 ± 2.488 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 1.253 ± 0.010 | 0.643 ± 0.010 | **0.129 ± 0.003** | 0.451 ± 0.016 | 5.212 ± 5.847 |
| bin_elementwise_mul_2048x2048 | 2.405 ± 0.854 | **2.127 ± 0.065** | 14.224 ± 0.628 | 17.519 ± 0.506 | 16.169 ± 3.298 |
| bin_elementwise_mul_512x512 | **0.074 ± 0.009** | 0.075 ± 0.001 | 0.080 ± 0.004 | 0.223 ± 0.009 | 0.122 ± 0.177 |
| bin_matmul_1024 | 44.350 ± 0.983 | **38.590 ± 0.168** | 51.928 ± 0.464 | 47.564 ± 0.817 | 57.654 ± 3.796 |
| bin_matmul_256 | 0.670 ± 0.014 | **0.596 ± 0.009** | 1.235 ± 0.005 | 0.815 ± 0.026 | 1.306 ± 0.891 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.012 ± 0.003 | **0.005 ± 0.000** | 0.021 ± 0.002 | 0.127 ± 0.022 | 0.010 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.021 ± 0.001** | 0.022 ± 0.001 | 0.095 ± 0.004 | 0.164 ± 0.022 | 0.036 ± 0.002 |
| bin_omeinsum_matmul_10x10 | 0.013 ± 0.000 | **0.007 ± 0.000** | 0.019 ± 0.001 | 0.076 ± 0.012 | 0.019 ± 0.000 |
| bin_outer_product_4096 | 55.548 ± 0.724 | 54.399 ± 0.167 | **44.726 ± 0.448** | 50.682 ± 1.778 | 229.364 ± 40.131 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 43.322 ± 0.628 | **41.200 ± 0.453** | 52.423 ± 1.010 | 49.921 ± 0.379 | 55.469 ± 10.504 |
| gm_queen5_5_3.wcsp | 6024.658 ± 25.494 | **5038.836 ± 87.102** | 5659.618 ± 34.656 | 6057.301 ± 47.993 | 8173.593 ± 64.878 |
| lm_batch_likelihood_brackets_4_4d | 21.778 ± 0.325 | 26.172 ± 0.261 | 27.592 ± 0.958 | **13.694 ± 0.526** | 30.405 ± 24.666 |
| lm_batch_likelihood_sentence_3_12d | **49.160 ± 0.595** | 103.948 ± 0.587 | 63.863 ± 0.500 | 78.734 ± 0.600 | 68.527 ± 8.285 |
| lm_batch_likelihood_sentence_4_4d | 23.830 ± 0.355 | 28.672 ± 0.284 | 29.570 ± 0.413 | **13.910 ± 0.227** | 22.853 ± 2.273 |
| nary_matmul_chain_64 | **0.030 ± 0.001** | **0.030 ± 0.005** | 0.051 ± 0.024 | 0.119 ± 0.010 | 0.049 ± 0.015 |
| str_matrix_chain_multiplication_100 | **9.174 ± 0.146** | 9.732 ± 0.115 | 15.285 ± 0.105 | 12.725 ± 0.076 | 15.079 ± 0.627 |
| str_mps_varying_inner_product_200 | **11.668 ± 0.121** | 12.885 ± 0.090 | 21.676 ± 0.319 | 19.553 ± 0.131 | 24.193 ± 2.602 |
| str_nw_mera_closed_120 | **1186.167 ± 2.474** | 1215.140 ± 7.748 | 1766.797 ± 13.503 | 1874.574 ± 18.230 | 1738.522 ± 45.560 |
| str_nw_mera_open_26 | **941.056 ± 2.938** | 1260.443 ± 4.373 | 1095.758 ± 6.039 | 1551.251 ± 17.378 | 1544.978 ± 12.788 |
| tensornetwork_permutation_focus_step409_316 | **268.038 ± 1.220** | 361.641 ± 5.496 | 753.313 ± 4.769 | 743.090 ± 175.721 | 478.184 ± 26.283 |
| tensornetwork_permutation_light_415 | **271.082 ± 1.241** | 312.188 ± 2.367 | 718.360 ± 4.680 | 717.436 ± 103.386 | 496.474 ± 11.104 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 3.151 ± 0.115 | **2.417 ± 0.013** | 3.532 ± 0.037 | 3.723 ± 0.113 | 8.326 ± 3.972 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.409 ± 0.016 | **0.316 ± 0.011** | 0.555 ± 0.012 | 0.576 ± 0.010 | 0.560 ± 1.093 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.641 ± 0.021 | 0.627 ± 0.009 | **0.121 ± 0.008** | 0.454 ± 0.010 | 2.296 ± 2.488 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 1.253 ± 0.010 | 0.643 ± 0.010 | **0.129 ± 0.003** | 0.451 ± 0.016 | 5.212 ± 5.847 |
| bin_elementwise_mul_2048x2048 | 2.405 ± 0.854 | **2.127 ± 0.065** | 14.224 ± 0.628 | 17.519 ± 0.506 | 16.169 ± 3.298 |
| bin_elementwise_mul_512x512 | **0.074 ± 0.009** | 0.075 ± 0.001 | 0.080 ± 0.004 | 0.223 ± 0.009 | 0.122 ± 0.177 |
| bin_matmul_1024 | 44.350 ± 0.983 | **38.590 ± 0.168** | 51.928 ± 0.464 | 47.564 ± 0.817 | 57.654 ± 3.796 |
| bin_matmul_256 | 0.670 ± 0.014 | **0.596 ± 0.009** | 1.235 ± 0.005 | 0.815 ± 0.026 | 1.306 ± 0.891 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.012 ± 0.003 | **0.005 ± 0.000** | 0.021 ± 0.002 | 0.127 ± 0.022 | 0.010 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.021 ± 0.001** | 0.022 ± 0.001 | 0.095 ± 0.004 | 0.164 ± 0.022 | 0.036 ± 0.002 |
| bin_omeinsum_matmul_10x10 | 0.013 ± 0.000 | **0.007 ± 0.000** | 0.019 ± 0.001 | 0.076 ± 0.012 | 0.019 ± 0.000 |
| bin_outer_product_4096 | 55.548 ± 0.724 | 54.399 ± 0.167 | **44.726 ± 0.448** | 50.682 ± 1.778 | 229.364 ± 40.131 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 43.322 ± 0.628 | **41.200 ± 0.453** | 52.423 ± 1.010 | 49.921 ± 0.379 | 55.469 ± 10.504 |
| gm_queen5_5_3.wcsp | **1857.806 ± 17.022** | 1967.639 ± 15.694 | 2634.368 ± 122.242 | 2182.506 ± 26.782 | 2952.282 ± 101.661 |
| lm_batch_likelihood_brackets_4_4d | 22.061 ± 0.413 | 24.658 ± 0.410 | 28.556 ± 0.476 | **12.574 ± 0.226** | 24.143 ± 28.071 |
| lm_batch_likelihood_sentence_3_12d | **50.229 ± 0.733** | 99.908 ± 1.381 | 68.353 ± 0.831 | 106.342 ± 5.273 | 83.632 ± 44.819 |
| lm_batch_likelihood_sentence_4_4d | 21.816 ± 1.121 | 27.310 ± 0.142 | 30.238 ± 0.246 | **12.528 ± 3.513** | 23.220 ± 11.689 |
| nary_matmul_chain_64 | **0.030 ± 0.001** | **0.030 ± 0.005** | 0.051 ± 0.024 | 0.119 ± 0.010 | 0.049 ± 0.015 |
| str_matrix_chain_multiplication_100 | **10.659 ± 0.188** | 11.331 ± 0.107 | 15.266 ± 0.092 | 12.548 ± 0.771 | 15.396 ± 1.058 |
| str_mps_varying_inner_product_200 | **13.348 ± 0.123** | 14.321 ± 0.128 | 20.372 ± 0.092 | 23.024 ± 0.754 | 22.171 ± 1.705 |
| str_nw_mera_closed_120 | 1160.362 ± 3.414 | **1082.849 ± 13.398** | 1399.785 ± 5.740 | 1464.210 ± 34.657 | 1409.246 ± 31.033 |
| str_nw_mera_open_26 | **950.716 ± 6.621** | 1267.862 ± 11.507 | 1120.187 ± 3.625 | 1590.713 ± 15.376 | 1497.564 ± 71.308 |
| tensornetwork_permutation_focus_step409_316 | **268.038 ± 1.220** | 361.641 ± 5.496 | 753.313 ± 4.769 | 743.090 ± 175.721 | 478.184 ± 26.283 |
| tensornetwork_permutation_light_415 | **271.082 ± 1.241** | 312.188 ± 2.367 | 718.360 ± 4.680 | 717.436 ± 103.386 | 496.474 ± 11.104 |

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261209_182733/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261209_182733/run.yaml`
- Timestamp: `2026-12-09T18:27:33.015853+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261209_182733`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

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

- `data/results/amd-cpu/cpu/einsum/20261209_182733/jax_cpu_t4_20261209_182733.log`
- `data/results/amd-cpu/cpu/einsum/20261209_182733/julia_omeinsum_t4_20261209_182733.log`
- `data/results/amd-cpu/cpu/einsum/20261209_182733/pytorch_cpu_t4_20261209_182733.log`
- `data/results/amd-cpu/cpu/einsum/20261209_182733/tenferro_eager_t4_20261209_182733.log`
- `data/results/amd-cpu/cpu/einsum/20261209_182733/tenferro_trace_t4_20261209_182733.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.810 ± 0.005 | **1.606 ± 0.011** | 2.283 ± 2.601 | 2.555 ± 0.612 | 8.743 ± 6.083 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.425 ± 0.015 | 0.363 ± 0.010 | **0.292 ± 0.013** | 0.575 ± 0.015 | 0.721 ± 0.981 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.254 ± 0.005 | 0.250 ± 0.011 | **0.078 ± 0.006** | 0.469 ± 0.020 | 2.894 ± 2.581 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.255 ± 0.012 | 0.254 ± 0.011 | **0.080 ± 0.009** | 0.359 ± 0.024 | 4.078 ± 5.205 |
| bin_elementwise_mul_2048x2048 | 0.840 ± 0.047 | **0.759 ± 0.082** | 5.403 ± 0.130 | 9.815 ± 0.500 | 18.238 ± 0.377 |
| bin_elementwise_mul_512x512 | **0.058 ± 0.003** | **0.058 ± 0.006** | 0.060 ± 0.013 | 0.233 ± 0.018 | 0.116 ± 0.810 |
| bin_matmul_1024 | 21.847 ± 0.466 | **18.935 ± 0.065** | 31.891 ± 0.256 | 26.332 ± 0.973 | 33.612 ± 8.290 |
| bin_matmul_256 | 0.400 ± 0.021 | **0.337 ± 0.013** | 0.815 ± 0.015 | 0.616 ± 0.034 | 0.727 ± 0.039 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.012 ± 0.000 | **0.008 ± 0.000** | 0.029 ± 0.002 | 0.128 ± 0.013 | 0.014 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.034 ± 0.001** | 0.035 ± 0.001 | 0.137 ± 0.013 | 0.185 ± 0.019 | **0.034 ± 0.001** |
| bin_omeinsum_matmul_10x10 | 0.026 ± 0.001 | 0.019 ± 0.000 | 0.030 ± 0.002 | 0.074 ± 0.016 | **0.017 ± 0.001** |
| bin_outer_product_4096 | 18.407 ± 0.357 | 18.023 ± 0.432 | **16.385 ± 0.471** | 26.377 ± 1.807 | 260.312 ± 30.022 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 20.703 ± 0.059 | **19.735 ± 0.019** | 27.233 ± 0.332 | 28.691 ± 0.997 | 36.978 ± 9.121 |
| gm_queen5_5_3.wcsp | 2819.510 ± 26.996 | 3104.580 ± 53.207 | **2417.491 ± 40.376** | 3851.726 ± 62.317 | 7431.587 ± 123.830 |
| lm_batch_likelihood_brackets_4_4d | **11.893 ± 0.087** | 16.630 ± 0.456 | 13.497 ± 0.220 | 17.871 ± 0.663 | 27.591 ± 13.534 |
| lm_batch_likelihood_sentence_3_12d | **24.016 ± 0.732** | 48.213 ± 0.732 | 53.150 ± 0.919 | 47.131 ± 7.443 | 58.321 ± 12.056 |
| lm_batch_likelihood_sentence_4_4d | **13.226 ± 0.286** | 17.765 ± 0.410 | 14.761 ± 0.313 | 18.968 ± 0.830 | 25.583 ± 5.117 |
| nary_matmul_chain_64 | **0.047 ± 0.001** | 0.050 ± 0.001 | 0.061 ± 0.002 | 0.161 ± 0.014 | 0.097 ± 0.029 |
| str_matrix_chain_multiplication_100 | **5.799 ± 0.094** | 8.327 ± 0.131 | 9.708 ± 0.104 | 12.747 ± 0.511 | 13.026 ± 0.728 |
| str_mps_varying_inner_product_200 | **11.141 ± 0.118** | 13.055 ± 0.134 | 21.892 ± 0.432 | 25.253 ± 0.558 | 24.535 ± 3.280 |
| str_nw_mera_closed_120 | **569.763 ± 9.174** | 620.930 ± 14.587 | 855.507 ± 9.729 | 924.266 ± 28.743 | 1076.178 ± 53.797 |
| str_nw_mera_open_26 | **510.101 ± 9.251** | 616.520 ± 11.502 | 531.715 ± 17.041 | 779.338 ± 18.972 | 1104.315 ± 35.760 |
| tensornetwork_permutation_focus_step409_316 | **149.335 ± 1.397** | 165.607 ± 1.212 | 300.414 ± 5.827 | 381.620 ± 12.950 | 445.823 ± 37.586 |
| tensornetwork_permutation_light_415 | 167.775 ± 0.674 | **135.095 ± 2.208** | 295.245 ± 4.189 | 388.332 ± 6.506 | 453.164 ± 33.010 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.810 ± 0.005 | **1.606 ± 0.011** | 2.283 ± 2.601 | 2.555 ± 0.612 | 8.743 ± 6.083 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.425 ± 0.015 | 0.363 ± 0.010 | **0.292 ± 0.013** | 0.575 ± 0.015 | 0.721 ± 0.981 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.254 ± 0.005 | 0.250 ± 0.011 | **0.078 ± 0.006** | 0.469 ± 0.020 | 2.894 ± 2.581 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.255 ± 0.012 | 0.254 ± 0.011 | **0.080 ± 0.009** | 0.359 ± 0.024 | 4.078 ± 5.205 |
| bin_elementwise_mul_2048x2048 | 0.840 ± 0.047 | **0.759 ± 0.082** | 5.403 ± 0.130 | 9.815 ± 0.500 | 18.238 ± 0.377 |
| bin_elementwise_mul_512x512 | **0.058 ± 0.003** | **0.058 ± 0.006** | 0.060 ± 0.013 | 0.233 ± 0.018 | 0.116 ± 0.810 |
| bin_matmul_1024 | 21.847 ± 0.466 | **18.935 ± 0.065** | 31.891 ± 0.256 | 26.332 ± 0.973 | 33.612 ± 8.290 |
| bin_matmul_256 | 0.400 ± 0.021 | **0.337 ± 0.013** | 0.815 ± 0.015 | 0.616 ± 0.034 | 0.727 ± 0.039 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.012 ± 0.000 | **0.008 ± 0.000** | 0.029 ± 0.002 | 0.128 ± 0.013 | 0.014 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.034 ± 0.001** | 0.035 ± 0.001 | 0.137 ± 0.013 | 0.185 ± 0.019 | **0.034 ± 0.001** |
| bin_omeinsum_matmul_10x10 | 0.026 ± 0.001 | 0.019 ± 0.000 | 0.030 ± 0.002 | 0.074 ± 0.016 | **0.017 ± 0.001** |
| bin_outer_product_4096 | 18.407 ± 0.357 | 18.023 ± 0.432 | **16.385 ± 0.471** | 26.377 ± 1.807 | 260.312 ± 30.022 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 20.703 ± 0.059 | **19.735 ± 0.019** | 27.233 ± 0.332 | 28.691 ± 0.997 | 36.978 ± 9.121 |
| gm_queen5_5_3.wcsp | **866.713 ± 9.196** | 939.500 ± 13.773 | 1071.160 ± 17.819 | 1466.054 ± 35.380 | 2668.528 ± 47.071 |
| lm_batch_likelihood_brackets_4_4d | **12.349 ± 0.199** | 15.981 ± 0.198 | 14.017 ± 0.166 | 18.312 ± 0.850 | 29.223 ± 26.287 |
| lm_batch_likelihood_sentence_3_12d | **24.968 ± 0.681** | 51.563 ± 0.944 | 31.221 ± 0.370 | 51.021 ± 11.819 | 82.007 ± 50.995 |
| lm_batch_likelihood_sentence_4_4d | **11.961 ± 0.273** | 17.561 ± 0.511 | 14.801 ± 0.180 | 18.261 ± 1.350 | 31.164 ± 10.623 |
| nary_matmul_chain_64 | **0.047 ± 0.001** | 0.050 ± 0.001 | 0.061 ± 0.002 | 0.161 ± 0.014 | 0.097 ± 0.029 |
| str_matrix_chain_multiplication_100 | **7.117 ± 0.238** | 8.253 ± 0.211 | 9.732 ± 0.185 | 13.082 ± 3.201 | 12.823 ± 1.666 |
| str_mps_varying_inner_product_200 | **12.947 ± 0.186** | 14.882 ± 0.190 | 25.277 ± 0.471 | 27.578 ± 0.621 | 21.328 ± 1.789 |
| str_nw_mera_closed_120 | 616.531 ± 14.264 | **575.141 ± 12.408** | 685.093 ± 6.872 | 753.424 ± 47.556 | 858.168 ± 60.143 |
| str_nw_mera_open_26 | **513.805 ± 11.489** | 635.660 ± 16.554 | 535.559 ± 19.753 | 798.395 ± 19.711 | 1091.803 ± 38.922 |
| tensornetwork_permutation_focus_step409_316 | **149.335 ± 1.397** | 165.607 ± 1.212 | 300.414 ± 5.827 | 381.620 ± 12.950 | 445.823 ± 37.586 |
| tensornetwork_permutation_light_415 | 167.775 ± 0.674 | **135.095 ± 2.208** | 295.245 ± 4.189 | 388.332 ± 6.506 | 453.164 ± 33.010 |
