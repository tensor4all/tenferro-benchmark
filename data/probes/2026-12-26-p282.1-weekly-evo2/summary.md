# p282.1 evo2-zen5-16c weekly benchmark summary (`a377cca1a6698cd8767038dd5b1476dd5ee4afe1`)

- **tenferro-rs revision (40-hex):** `a377cca1a6698cd8767038dd5b1476dd5ee4afe1` (`v0.16.0`)
- **Harness revision (`tenferro-benchmark`, 40-hex):** `f4baf7a9e53c614801e5d242bf509bc393c048d3`
- **Host:** `EVO-X2` (`AMD RYZEN AI MAX+ 395 w/ Radeon 8060S`, `nproc=16`, SMT off, `cpus_allowed=0-15`)
- **Power state:** `governor=performance`, `boost=0` (all 16 per-CPU boost files `0`, `whole_host=0`), `scaling_max_freq=3000000` kHz
- **Collection dates (UTC):** `2026-12-25` to `2026-12-26` (harvested `2026-12-31`)
- **Slurm jobs:** `3775`–`3784` (10 cells: 9 weekly cells + `cpu/latency` pilot)
- **Total summary rows:** `10081` (`0` failed, `0` missing)

## Cell Manifest

| Cell | Job | Partition | Threads | Suites | Wall (s) | Rows | Status |
| --- | ---: | --- | --- | --- | ---: | ---: | --- |
| `latency` | 3775 | `bench` | `1 8` | `cpu/latency` | 61.4 | 16 | `ok` |
| `einsum-t1` | 3776 | `bench` | `1` | `cpu/einsum,cpu/cpu_ops,cpu/linalg_jvp_vjp` | 2689.1 | 1756 | `ok` |
| `einsum-t4` | 3777 | `bench` | `4` | `cpu/einsum,cpu/cpu_ops,cpu/linalg_jvp_vjp` | 1789.2 | 1756 | `ok` |
| `einsum-t8` | 3778 | `bench` | `8` | `cpu/einsum,cpu/cpu_ops,cpu/linalg_jvp_vjp` | 1648.3 | 1756 | `ok` |
| `fft` | 3779 | `perf` | `1 4` | `cpu/fft` | 41.2 | 96 | `ok` |
| `small_work` | 3780 | `perf` | `1 4 8` | `cpu/small_work` | 228.9 | 216 | `ok` |
| `session_matrix` | 3781 | `perf` | `1 4 8` | `cpu/session_matrix` | 100.6 | 129 | `ok` |
| `overhead_smoke` | 3782 | `perf` | `1` | `cpu/overhead_smoke` | 6.9 | 12 | `ok` |
| `public_api` | 3783 | `bench` | `4 8` | `cpu/public_api` | 1105.5 | 3184 | `ok` |
| `perf_issues` | 3784 | `bench` | `1 4 8` | `cpu/perf_issues` | 1021.2 | 1160 | `ok` |

## Throughput Suites (ms, compute/bandwidth-bound — never mixed with latency)

| Suite | Jobs | Unit | Rows (ok / other) | Comparison (tenferro / ref) | Pairs | Geomean | Median |
| --- | --- | --- | --- | --- | ---: | ---: | ---: |
| `cpu/einsum` | 3776,3777,3778 | ms | 720 / 0 | `tenferro-trace` / `pytorch-cpu` | 144 | 0.555x | 0.487x |
|  |  |  |  | `tenferro-eager` / `pytorch-cpu` | 144 | 0.576x | 0.524x |
|  |  |  |  | `tenferro-trace` / `jax-cpu` | 144 | 0.318x | 0.396x |
|  |  |  |  | `tenferro-trace` / `omeinsum_path` | 144 | 0.272x | 0.309x |
| `cpu/cpu_ops` | 3776,3777,3778 | ms | 3588 / 0 | `tenferro-trace` / `pytorch-cpu` | 897 | 0.484x | 0.538x |
|  |  |  |  | `tenferro-eager` / `pytorch-cpu` | 897 | 0.606x | 0.688x |
|  |  |  |  | `tenferro-trace` / `jax-cpu` | 897 | 0.671x | 0.727x |
| `cpu/linalg_jvp_vjp` | 3776,3777,3778 | ms | 960 / 0 | `tenferro-trace` / `pytorch-cpu` | 240 | 0.371x | 0.372x |
|  |  |  |  | `tenferro-eager` / `pytorch-cpu` | 240 | 0.739x | 0.802x |
|  |  |  |  | `tenferro-trace` / `jax-cpu` | 240 | 1.403x | 1.554x |
| `cpu/fft` | 3779 | ms | 64 / 32 | `tenferro-fft-executor-cached` / `pytorch-cpu` | 16 | 0.631x | 0.595x |
|  |  |  |  | `tenferro-fft-trace` / `pytorch-cpu` | 16 | 0.628x | 0.598x |
|  |  |  |  | `tenferro-fft-eager` / `pytorch-cpu` | 16 | 0.633x | 0.597x |
| `cpu/public_api` | 3783 | ms | 3026 / 158 | `tenferro-direct` / `pytorch-cpu` | 680 | 0.577x | 0.634x |
|  |  |  |  | `tenferro-trace` / `pytorch-cpu` | 586 | 0.581x | 0.701x |
|  |  |  |  | `tenferro-direct` / `jax-cpu` | 662 | 0.414x | 0.410x |
|  |  |  |  | `tenferro-direct` / `julia-base` | 200 | 0.333x | 0.311x |

## Latency and Overhead Suites (us/op or ns/op — separate regime)

| Suite | Job | Unit | Rows | Complete | Failed | Noisy | Notes |
| --- | ---: | --- | ---: | --- | ---: | ---: | --- |
| `cpu/latency` | 3775 | µs/op | 16 | yes | 0 | 0 | 16 arm rows (20 rows.jsonl incl. backward breakdown, 120 samples); 1/8 arm gates met (`forward_direct_vs_inference_t1` 0.982x) + 2/2 backward breakdown gates met (`0.841x`/`0.866x`) |
| `cpu/overhead_smoke` | 3782 | ns | 12 | yes | 0 | 0 | 12 rows at 1T (steady-state + run_prepared diagnostics) |
| `cpu/small_work` | 3780 | ns | 216 | yes | 0 | 0 | 216 rows at 1T/4T/8T (+114 alloc rows); wall 228.9s > 120s diagnostic budget |
| `cpu/session_matrix` | 3781 | ns | 129 | yes | 0 | 2 | 129 rows at 1T/4T/8T; 2 noisy rows |
| `cpu/perf_issues` | 3784 | ns/op | 1160 | yes | 0 | 64 | 1160 rows at 1T/4T/8T; 64 noisy rows; 18 cases below 2 ms calibration target_ns |

### `cpu/latency` Pilot Detail (job `3775`, f32 `[2,2]` exp chain vs LibTorch `2.7.0+cpu`)

| tenferro-rs rev | arm | threads | tenferro us/op | LibTorch C++ us/op | tenferro / LibTorch | gate (<=1.0x) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `a377cca1a6698cd8767038dd5b1476dd5ee4afe1` | `forward_direct_vs_inference` | 1 | 0.602 | 0.613 | 0.982x | `met` |
| `a377cca1a6698cd8767038dd5b1476dd5ee4afe1` | `forward_direct_vs_inference` | 8 | 0.638 | 0.612 | 1.042x | `above_target` |
| `a377cca1a6698cd8767038dd5b1476dd5ee4afe1` | `forward_eager_untracked` | 1 | 0.805 | 0.702 | 1.146x | `above_target` |
| `a377cca1a6698cd8767038dd5b1476dd5ee4afe1` | `forward_eager_untracked` | 8 | 0.837 | 0.701 | 1.194x | `above_target` |
| `a377cca1a6698cd8767038dd5b1476dd5ee4afe1` | `forward_eager_tracked` | 1 | 2.736 | 1.306 | 2.094x | `above_target` |
| `a377cca1a6698cd8767038dd5b1476dd5ee4afe1` | `forward_eager_tracked` | 8 | 2.777 | 1.315 | 2.112x | `above_target` |
| `a377cca1a6698cd8767038dd5b1476dd5ee4afe1` | `forward_backward_eager_tracked` | 1 | 4.877 | 4.354 | 1.120x | `above_target` |
| `a377cca1a6698cd8767038dd5b1476dd5ee4afe1` | `forward_backward_eager_tracked` | 8 | 4.974 | 4.364 | 1.140x | `above_target` |
| `a377cca1a6698cd8767038dd5b1476dd5ee4afe1` | `backward` | 1 | 2.399 | 2.852 | 0.841x | `met` |
| `a377cca1a6698cd8767038dd5b1476dd5ee4afe1` | `backward` | 8 | 2.468 | 2.850 | 0.866x | `met` |

Observed post-subprocess CPU MHz (`cpu/latency`, job `3775`, 0 missing out of 120 sample records):

| threads | records | measured CPUs | measured min / median / max MHz | observer min / median / max MHz |
| ---: | ---: | --- | --- | --- |
| 1 | 60 | `[0]` | 2974.6 / 2982.7 / 2987.2 | 2000.0 / 2000.0 / 2992.6 |
| 8 | 60 | `[0, 1, 2, 3, 4, 5, 6, 7]` | 2000.0 / 2000.0 / 2987.1 | 2000.0 / 2000.0 / 2993.4 |

### `cpu/overhead_smoke` Detail (job `3782`, 1T)

| case | scope | median (ns/op) | IQR (ns/op) | allocs/op |
| --- | --- | ---: | ---: | ---: |
| `concatenate_axis1_f64_8x8x8` | `steady_state_host_api` | 2561.60 | 11.54 | 0.0 |
| `einsum_prepared_f64_n2` | `steady_state_host_api` | 263.26 | 1.79 | 2.0 |
| `einsum_prepared_f64_n4` | `steady_state_host_api` | 251.81 | 1.08 | 2.0 |
| `owned_add_into_f64_n4` | `steady_state_host_api` | 555.92 | 2.42 | 0.0 |
| `owned_dot_general_into_f64_n4` | `steady_state_host_api` | 112.24 | 0.45 | 0.0 |
| `permute_materialize_f64_r4_4x4x4x4` | `steady_state_host_api` | 2587.87 | 6.90 | 0.0 |
| `prepared_mul_add_f64_budget1_32x32x32_session_entry_diagnostic` | `public_path_latency_including_internal_session_entry` | 19880.48 | 377.48 | 11.0 |
| `prepared_mul_add_f64_budget2_32x32x32_session_entry_diagnostic` | `public_path_latency_including_internal_session_entry` | 15542.50 | 51.24 | 11.0 |
| `reduce_axis_f64_8x8x8` | `steady_state_host_api` | 3289.21 | 8.56 | 0.0 |
| `typed_elemwise_f64_add_bcast_8x8x8` | `steady_state_host_api` | 1944.14 | 4.83 | 0.0 |
| `typed_elemwise_f64_add_bcast_n16` | `steady_state_host_api` | 1579.12 | 6.67 | 0.0 |
| `typed_elemwise_f64_add_permuted_view_8x8x8` | `steady_state_host_api` | 1826.19 | 3.89 | 0.0 |

## Data Quality Notes

1. **Frequency sampling:** `cpu/latency` (job `3775`) records `observed_cpu_mhz_after` on all 120/120 sample records (0 missing). At 8T, post-subprocess MHz on idle cores drops to `2000.0` MHz median (max `2987.1` MHz) under `amd-pstate-epp` because readings occur after each short subprocess exits. The 9 standard weekly cells (jobs `3776`–`3784`) verify `boost=0` (per-CPU, 16/16), `scaling_max_freq=3000000` kHz, and `governor=performance` before and after each job via `scripts/evo2/run.sbatch`, and do not record per-case CPU MHz samples.
2. **Short-op calibration below `target_ns`:** `0` cases in `cpu/latency`, `cpu/small_work`, `cpu/session_matrix`, and `cpu/overhead_smoke` fell below `calibration.target_ns`. In `cpu/perf_issues`, `18` of `1160` rows had `calibration.elapsed_ns < 2000000` ns (`followup_metadata_{transpose,slice,reshape}_view_julia-base` at 1T/4T/8T, `erased_construct_f64_col_n65536` at 1T/4T/8T, `eager_leaf_import_f32_variable_from_{784x128,1024x1024}` at 1T, and `eager_leaf_owned_f64_{constant,variable}_from_2048x2048` at 1T/4T) due to iteration/retained-memory bounds; all 18 passed correctness.
3. **Noisy rows:** `cpu/session_matrix` has `2` noisy rows (`stream_f64_fresh_len32_einsum_alloc[faer]@t1`, `solve_n32_count1024[pytorch]@t8`) and `cpu/perf_issues` has `64` noisy rows (retained visible per suite policy; `0` failed, `0` missing).
4. **Wall-time diagnostic budget:** `cpu/small_work` (job `3780`) ran in `228.9 s` vs its `120.0 s` diagnostic budget (`over_budget; diagnostic only`, all 216 cases complete and passed).
5. **PyTorch wheel metadata:** Jobs `3776`–`3779` and `3783` recorded `torch 2.12.0+cpu` (Intel MKL 2024.2), whereas jobs `3775`, `3780`–`3782`, and `3784` recorded `torch 2.12.0+cu130` (Intel MKL 2024.2) from `uv.lock`; all ran on CPU with MKL.
