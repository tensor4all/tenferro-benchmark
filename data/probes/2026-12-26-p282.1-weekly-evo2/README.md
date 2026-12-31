# `a377cca1a6698cd8767038dd5b1476dd5ee4afe1`: evo2 weekly tenferro-benchmark cells (p282.1, 9 cells + `cpu/latency`)

- **tenferro-rs revision (40-hex):** `a377cca1a6698cd8767038dd5b1476dd5ee4afe1` (`v0.16.0`)
- **Harness revision (`tenferro-benchmark`, 40-hex):** `f4baf7a9e53c614801e5d242bf509bc393c048d3`
- **Host:** `EVO-X2` (`AMD RYZEN AI MAX+ 395 w/ Radeon 8060S`, `nproc=16`, SMT off, Slurm `--exclusive`, `cpus_allowed=0-15`, L3 domains `0-7` / `8-15`)
- **Power state:** `governor=performance`, `boost=0` (`cpufreq_boost_per_cpu.were_all_zero=true` across all 16 CPUs; `whole_host=0`), `scaling_max_freq=3000000` kHz (`3.0 GHz` cap), `amd-pstate-epp`, verified before and after every job
- **Collection date (UTC):** `2026-12-25` to `2026-12-26` (harvested `2026-12-31`)
- **Source run dir on `evo2`:** `~/work/tenferro-bench-weekly/run-p282.1-v016` (raw runs kept on `evo2`; canonical `result/evo2-zen5-16c/` stays at the newer `2026-12-28` `p337.2` `v0.19.0` publication)
- **Slurm jobs (10/10 completed, `0` failed):** `3775` (`latency`), `3776` (`einsum-t1`), `3777` (`einsum-t4`), `3778` (`einsum-t8`), `3779` (`fft`), `3780` (`small_work`), `3781` (`session_matrix`), `3782` (`overhead_smoke`), `3783` (`public_api`), `3784` (`perf_issues`)
- **Total rows:** `10081` normalized summary rows across 10 suites (`0` failed, `0` missing), plus `1,794` `publication_gate` rows, `114` `small_work` allocation rows, and `20` `cpu/latency` breakdown rows

## Committed files

- `jobs.tsv` — Slurm job manifest for all 10 cells (`3775`–`3784`).
- `rows.tsv` — unified flat table of all `10081` normalized rows across all 10 suites (full 40-hex revision, job id, cell, suite, regime, case, group, backend, median, IQR, unit, status, host/power metadata on every row).
- `summary.md` / `summary.json` — human-readable and machine-readable summaries with throughput and latency regimes kept separate.
- `cells/` — per-cell raw CSV/JSONL rows, `case_status.json`, `wall_command.json`, `cpu_info.md`, `thread_env.txt`, `latency/` report/ratio/gates/host/MHz files, and `cells/metadata.json` (sanitized `run.yaml` provenance for all 10 cells).

## Cells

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

## Summary (Throughput Suites — ms)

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

## Summary (Latency & Overhead Suites — us/op or ns/op, separate regime)

| Suite | Job | Unit | Rows | Complete | Failed | Noisy | Notes |
| --- | ---: | --- | ---: | --- | ---: | ---: | --- |
| `cpu/latency` | 3775 | µs/op | 16 | yes | 0 | 0 | 16 arm rows (20 rows.jsonl incl. backward breakdown, 120 samples); 1/8 arm gates met (`forward_direct_vs_inference_t1` 0.982x) + 2/2 backward breakdown gates met (`0.841x`/`0.866x`) |
| `cpu/overhead_smoke` | 3782 | ns | 12 | yes | 0 | 0 | 12 rows at 1T (steady-state + run_prepared diagnostics) |
| `cpu/small_work` | 3780 | ns | 216 | yes | 0 | 0 | 216 rows at 1T/4T/8T (+114 alloc rows); wall 228.9s > 120s diagnostic budget |
| `cpu/session_matrix` | 3781 | ns | 129 | yes | 0 | 2 | 129 rows at 1T/4T/8T; 2 noisy rows |
| `cpu/perf_issues` | 3784 | ns/op | 1160 | yes | 0 | 64 | 1160 rows at 1T/4T/8T; 64 noisy rows; 18 cases below 2 ms calibration target_ns |

### `cpu/latency` pilot (job `3775`)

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

See [`summary.md`](summary.md) for the full `cpu/latency` MHz table, `cpu/overhead_smoke` breakdown, and complete data-quality notes.
