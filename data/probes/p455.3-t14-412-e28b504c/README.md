# p455.3 — T14 412 frozen rows: crates.io tenferro 0.19.1 vs redesign/one-route head `e28b504c`

Quiet-host evo2 paired measurement of the 412 frozen T14 CPU benchmark rows comparing published crates.io `tenferro 0.19.1` (`before`) against `tensor4all/tenferro-rs` branch `redesign/one-route` head `e28b504c99660ccd70c4de75fd2aa16b11958847` (`after`).

## Source and host

- **`before` (published arm):** crates.io `tenferro 0.19.1` (`tenferro-cpu`/`tensor`/`linalg`/`runtime`/`ad` `=0.19.1`, release commit `c86b7f13d505f183db97e896f4cf1eb9f6f41641`).
- **`after` (head arm):** `tensor4all/tenferro-rs` branch `redesign/one-route` at `e28b504c99660ccd70c4de75fd2aa16b11958847`.
- **Toolchain:** `rustc 1.100.1 (20ddd0171 2026-11-25)`, `cargo 1.100.1 (3acc79c0c 2026-11-05)`, `--release --locked -j4`, `RUSTC_WRAPPER=""`, `RUSTFLAGS` unset.
- **Host:** `EVO-X2` (AMD Ryzen AI MAX+ 395), `nproc 16` (`nproc_all=16`), `cpus_allowed_list=0-15`, Slurm partition `perf`, `--exclusive`.
- **Power / frequency profile:** `boost=0`, `governor=performance`, `scaling_max_freq=3000000` verified on all 16 CPUs before and after every job and before and after every suite group across all 120 per-group `meta.txt` records.
- **Thread environment:** `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `BLIS_NUM_THREADS`, `RAYON_NUM_THREADS`, and `NUMEXPR_NUM_THREADS` are all `UNSET` in the parent Slurm job environment; `scripts/run_cell.py` sets `RAYON_NUM_THREADS` to the cell thread width (`1`, `4`, or `8`) while keeping the other five unset.
- **Work folder on evo2:** `$WORKDIR` (`p455.3-t14-412-e28b504c` under the evo2 work root).

## Protocol

- **Cells:**
  - `cell-1t` (job `11207`): 65 frozen rows at `T=1` (`cpu/cpu_ops` 15, `cpu/perf_issues` 48 [25 `perf_issue_case` + 23 `cpu-followup-mwe`], `cpu/overhead_smoke` 2), pinned to `taskset -c 0` with observer CPU `1`.
  - `cell-threaded` (job `11208`): 347 frozen rows (`T=4`: 176 rows [`cpu/cpu_ops` 15, `cpu/perf_issues` 39, `cpu/public_api` 122] pinned to `0-3` with observer CPU `4`; `T=8`: 171 rows [`cpu/cpu_ops` 15, `cpu/perf_issues` 34, `cpu/public_api` 122] pinned to `0-7` with observer CPU `8`).
- **Rounds and ordering:** 5 rounds per cell, alternating `before` (`AB-1`) then `after` (`AB-2`) in each round (`ABABABABAB` as implemented in `scripts/cell.sbatch`), giving 5 `before` + 5 `after` launches per row (4,120 raw row records across 30 `rows-t*.tsv` files).
- **Idle gate:** 3 s idle gate (`BENCHMARK_IDLE_WINDOW_SECONDS=3`, `BENCHMARK_IDLE_MAX_BUSY=0.05`) excluding the job's own ancestor PID chain runs before every suite group.
- **MHz sampling:** 1 ms sampler pinned to the observer CPU reads `/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq`, recording `mhz_median`, `mhz_p5`, `mhz_p95`, `mhz_min`, and `mhz_samples` per row.

## Jobs

| kind | cell | job_id | dependency | time_limit | nice | state | exit | runtime | notes |
| --- | --- | ---: | --- | --- | ---: | --- | --- | --- | --- |
| build | before | 11190 | - | 00:30:00 | 13000 | COMPLETED | 0:0 | 00:14:11 | crates.io `tenferro 0.19.1` (`c86b7f13`) |
| build | after | 11191 | - | 00:30:00 | 13000 | COMPLETED | 0:0 | 00:15:24 | head `e28b504c` |
| cell | 1t | 11192 | afterok:11190:11191 | 00:20:00 | 12000 | FAILED | 1:0 | 00:00:05 | superseded: idle gate matched own `run_cell.py` PID before `26dbb53f`; 0 rows |
| cell | threaded | 11193 | afterok:11190:11191,afterany:11192 | 00:50:00 | 15000 | FAILED | 1:0 | 00:00:04 | superseded: same idle gate PID issue before `26dbb53f`; 0 rows |
| cell | 1t | 11207 | - | 00:20:00 | 12000 | COMPLETED | 0:0 | 00:06:20 | 65 rows × 5 rounds × 2 arms = 650 raw rows, all `ok` |
| cell | threaded | 11208 | afterany:11207 | 00:50:00 | 15000 | COMPLETED | 0:0 | 00:12:43 | 347 rows × 5 rounds × 2 arms = 3,470 raw rows, all `ok` |

## Validation summary

- **Row completeness:** 65 (`cell-1t`) + 347 (`cell-threaded`: 176 at `T=4` + 171 at `T=8`) = **412 / 412** summary rows, **4,120 / 4,120** raw launch rows, **0 missing**, **0 non-`ok`**, **0 non-finite** timings.
- **Host/power invariants:** every raw row records `host=EVO-X2`, `nproc=16`, `nproc_all=16`, `cpus_allowed_list=0-15`; all 120 group `meta.txt` files record `boost=0`, `governor=performance`, `scaling_max_freq=3000000` on all 16 CPUs before and after execution.
- **Residuals and correctness:**
  - `cpu/perf_issues` (`perf_issue_case`, 52 rows × 10 launches = 520 runs): 520/520 `correctness_status=passed`; 470 runs emit numeric `max_rel_error`, all finite (`max = 1.234e-06` on both `before` and `after`); 50 runs across 3 cases (`analytic_neg_f64_sweep_32MiB_t1`, `gemm_bound_f64_t1_t8_scaling`, `lu_batched_f64_factor_n16_b1024`) pass with `max_rel_error: null`.
  - `cpu/perf_issues` (`cpu-followup-mwe`, 69 rows × 10 launches = 690 runs): 0 non-finite output values; 69/69 cases have identical `outputs` between `before` and `after`.
  - `cpu/overhead_smoke` (`perf_issue_case`, 2 rows × 10 launches = 20 runs): 20/20 `correctness_status=passed` (`max_rel_error: null`).
  - `cpu/cpu_ops` (45 rows × 10 launches = 450 runs) and `cpu/public_api` (244 `tenferro-direct` rows × 10 launches = 2,440 runs): 100% `status=ok`, all finite.

### Clock (MHz) summary

| cell | threads | pin / observer | side | raw rows | median of `mhz_median` | median of `mhz_p5` | median of `mhz_p95` | min of `mhz_min` |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| cell-1t | 1 | `0 / 1` | before | 325 | 2980.6 | 2978.4 | 2983.4 | 2000.0 |
| cell-1t | 1 | `0 / 1` | after | 325 | 2980.8 | 2978.6 | 2983.8 | 2000.0 |
| cell-threaded | 4 | `0-3 / 4` | before | 880 | 2968.8 | 2954.6 | 2985.2 | 2000.0 |
| cell-threaded | 4 | `0-3 / 4` | after | 880 | 2968.8 | 2954.1 | 2984.2 | 2000.0 |
| cell-threaded | 8 | `0-7 / 8` | before | 855 | 2972.3 | 2952.2 | 2995.2 | 2000.0 |
| cell-threaded | 8 | `0-7 / 8` | after | 855 | 2971.8 | 2952.2 | 2995.7 | 2000.0 |

**2000.0 MHz sampler note:** All 65 `cell-1t` summary rows span `2970.7-2983.9 MHz` across both arms' summary medians (`2962.9-2985.4 MHz` across the 650 raw launches; `cpu0` is the sole pinned CPU). In `cell-threaded`, 23 of 347 summary rows (`12` at `T=4`, `11` at `T=8`; `21` on `before`, `22` on `after`, `20` on both — tiny `2x2`/`64x64` `cpu_ops`, metadata views, `householder_qr 768x384`, `gemm_c64_mm256_t1`) record `2000.0 MHz` on `before` and/or `after` because the 1 ms sampler reads `cpu0/cpufreq/scaling_cur_freq` while work inside `taskset -c 0-3` or `0-7` executes on other allowed CPUs and `cpu0` idles at its 2000 MHz floor (the same sampler behavior documented in p442.3). All 12 `>5%` regressions have `2966.8-3000.7 MHz` medians on both arms.

## Per-suite results

### `cell-1t` (job 11207, `T=1`, 65 rows)

| suite | rows | before med (ms) | after med (ms) | ratio med (after/before) | ratio geomean | min..max ratio | residuals / correctness |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `cpu/cpu_ops` | 15 | 0.0584 | 0.0565 | 0.9929 | 0.9949 | 0.9680..1.0230 | 150/150 `ok` (finite) |
| `cpu/perf_issues` | 48 | 1.0223 | 1.0097 | 1.0000 | 1.0011 | 0.9665..1.0459 | 250/250 `passed` (220 finite `max_rel_error` <= 1.234e-06, 30 null); 230/230 followup outputs finite & exact match |
| `cpu/overhead_smoke` | 2 | 0.0115 | 0.0113 | 1.0052 | 1.0048 | 0.9776..1.0327 | 20/20 `passed` (`max_rel_error` null) |
| **All** | **65** | **0.7332** | **0.7316** | **0.9998** | **0.9998** | **0.9665..1.0459** | 650/650 `ok`, all finite |

### `cell-threaded` combined (job 11208, `T=4` + `T=8`, 347 rows)

| suite | rows | before med (ms) | after med (ms) | ratio med (after/before) | ratio geomean | min..max ratio | residuals / correctness |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `cpu/cpu_ops` | 30 | 0.0582 | 0.0566 | 0.9949 | 0.9925 | 0.9281..1.0472 | 300/300 `ok` (finite) |
| `cpu/perf_issues` | 73 | 0.5054 | 0.4873 | 1.0004 | 1.0011 | 0.9641..1.0413 | 270/270 `passed` (250 finite `max_rel_error` <= 1.234e-06, 20 null); 460/460 followup outputs finite & exact match |
| `cpu/public_api` | 244 | 1.1701 | 1.1759 | 1.0002 | 0.9966 | 0.5027..1.1080 | 2440/2440 `ok` (finite) |
| **All** | **347** | **0.6756** | **0.6727** | **1.0000** | **0.9972** | **0.5027..1.1080** | 3470/3470 `ok`, all finite |

#### `cell-threaded` at `T=4` (176 rows)

| suite | rows | before med (ms) | after med (ms) | ratio med (after/before) | ratio geomean | min..max ratio | residuals / correctness |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `cpu/cpu_ops` | 15 | 0.0587 | 0.0564 | 0.9942 | 0.9961 | 0.9605..1.0472 | 150/150 `ok` (finite) |
| `cpu/perf_issues` | 39 | 0.4295 | 0.4293 | 1.0004 | 1.0025 | 0.9642..1.0413 | 160/160 `passed` (150 finite `max_rel_error` <= 1.234e-06, 10 null); 230/230 followup exact match |
| `cpu/public_api` | 122 | 1.4957 | 1.5057 | 1.0000 | 0.9984 | 0.6624..1.1048 | 1220/1220 `ok` (finite) |
| **All** | **176** | **0.6615** | **0.6625** | **1.0000** | **0.9991** | **0.6624..1.1048** | 1760/1760 `ok`, all finite |

#### `cell-threaded` at `T=8` (171 rows)

| suite | rows | before med (ms) | after med (ms) | ratio med (after/before) | ratio geomean | min..max ratio | residuals / correctness |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `cpu/cpu_ops` | 15 | 0.0577 | 0.0567 | 0.9955 | 0.9888 | 0.9281..1.0185 | 150/150 `ok` (finite) |
| `cpu/perf_issues` | 34 | 0.8078 | 0.8054 | 0.9994 | 0.9994 | 0.9641..1.0251 | 110/110 `passed` (100 finite `max_rel_error` <= 1.234e-06, 10 null); 230/230 followup exact match |
| `cpu/public_api` | 122 | 1.0057 | 1.0068 | 1.0003 | 0.9947 | 0.5027..1.1080 | 1220/1220 `ok` (finite) |
| **All** | **171** | **0.8354** | **0.8299** | **1.0002** | **0.9951** | **0.5027..1.1080** | 1710/1710 `ok`, all finite |

## Notable rows (`|delta| > 5%`, 24 of 412 rows)

Sorted worst-first by `after / before` ratio (`< 1.0` is faster on `e28b504c`, `> 1.0` is slower; 0 rows exceed `±5%` in `cell-1t`, 12 regressions and 12 speedups in `cell-threaded`):

| suite | case | dtype | T | shape | before (ms) | after (ms) | ratio | delta % | before / after MHz |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| `cpu/public_api` | `det` | `f64` | 8 | `1024x1024` | 5.1310 | 5.6853 | 1.1080 | +10.804% | 2997.3 / 2999.9 |
| `cpu/public_api` | `lu` | `f64` | 8 | `1024x1024` | 5.0764 | 5.6111 | 1.1053 | +10.533% | 2992.1 / 2997.2 |
| `cpu/public_api` | `lu` | `f64` | 4 | `1024x1024` | 6.0793 | 6.7161 | 1.1048 | +10.476% | 2975.3 / 2977.2 |
| `cpu/public_api` | `norm_fro` | `f64` | 4 | `2048x2048` | 0.1509 | 0.1662 | 1.1013 | +10.130% | 2988.5 / 2984.9 |
| `cpu/public_api` | `norm_fro` | `f64` | 8 | `2048x2048` | 0.0948 | 0.1043 | 1.1007 | +10.066% | 2982.3 / 2986.1 |
| `cpu/public_api` | `slogdet` | `f64` | 4 | `1024x1024` | 6.1435 | 6.7467 | 1.0982 | +9.818% | 2975.3 / 2980.0 |
| `cpu/public_api` | `det` | `f64` | 4 | `1024x1024` | 6.1673 | 6.7724 | 1.0981 | +9.811% | 2977.5 / 2980.7 |
| `cpu/public_api` | `slogdet` | `f64` | 8 | `1024x1024` | 5.1516 | 5.5945 | 1.0860 | +8.598% | 2992.3 / 2996.7 |
| `cpu/public_api` | `batched_triangular_solve` | `f64` | 8 | `1024x2x2,rhs=1` | 0.0367 | 0.0395 | 1.0777 | +7.768% | 2967.6 / 2972.0 |
| `cpu/public_api` | `batched_triangular_solve` | `f64` | 4 | `1024x2x2,rhs=1` | 0.0369 | 0.0397 | 1.0767 | +7.668% | 2966.8 / 2966.8 |
| `cpu/public_api` | `cholesky` | `f64` | 8 | `1536x1536` | 4.7951 | 5.0896 | 1.0614 | +6.141% | 2998.4 / 3000.7 |
| `cpu/public_api` | `batched_lu` | `f64` | 8 | `1x32x32` | 0.0088 | 0.0092 | 1.0511 | +5.114% | 2972.2 / 2971.6 |
| `cpu/public_api` | `reduce_prod_contiguous_axis` | `f64` | 4 | `2048x2048` | 0.1603 | 0.1517 | 0.9465 | -5.347% | 2974.7 / 2975.0 |
| `cpu/public_api` | `reduce_sum_contiguous_axis` | `f64` | 8 | `2048x2048` | 0.0906 | 0.0852 | 0.9405 | -5.948% | 2928.5 / 2930.7 |
| `cpu/public_api` | `slice` | `f64` | 4 | `4194304 -> 2096128` | 0.6147 | 0.5746 | 0.9347 | -6.530% | 2979.7 / 2980.7 |
| `cpu/public_api` | `dynamic_update_slice` | `f64` | 8 | `2097152` | 0.2164 | 0.2022 | 0.9346 | -6.545% | 3000.2 / 2996.0 |
| `cpu/cpu_ops` | `svd` | `f64` | 8 | `2x2` | 0.0098 | 0.0091 | 0.9281 | -7.187% | 2000.0 / 2000.0 |
| `cpu/public_api` | `pad` | `f64` | 8 | `2097152` | 0.0831 | 0.0770 | 0.9267 | -7.327% | 2979.3 / 2980.0 |
| `cpu/public_api` | `reduce_sum_contiguous_axis` | `f64` | 4 | `2048x2048` | 0.1626 | 0.1498 | 0.9211 | -7.890% | 2955.6 / 2948.3 |
| `cpu/public_api` | `reduce_prod_contiguous_axis` | `f64` | 8 | `2048x2048` | 0.0914 | 0.0817 | 0.8944 | -10.563% | 2983.8 / 2984.0 |
| `cpu/public_api` | `reduce_min_all` | `f64` | 4 | `8192x4096` | 5.1557 | 4.4933 | 0.8715 | -12.849% | 2972.1 / 2971.9 |
| `cpu/public_api` | `slice` | `f64` | 8 | `4194304 -> 2096128` | 0.5436 | 0.4258 | 0.7834 | -21.657% | 2996.2 / 2993.1 |
| `cpu/public_api` | `masked_log_softmax_contiguous_axis` | `f64` | 4 | `1024x64` | 0.0449 | 0.0297 | 0.6624 | -33.763% | 2982.3 / 2984.4 |
| `cpu/public_api` | `masked_log_softmax_contiguous_axis` | `f64` | 8 | `1024x64` | 0.0386 | 0.0194 | 0.5027 | -49.731% | 2999.6 / 2999.8 |

## Binary SHA-256 provenance

| binary | `before` (crates.io `0.19.1`) sha256 | `after` (`e28b504c`) sha256 |
| --- | --- | --- |
| `benchmark_cpu_public_api` | `7a554e195fb8c89c7dbd904ceab6fefa1de660a5e0dd15c8252b9f9b5c53bf48` | `9b21c1f1b85bcf77622661abc3b9709c6ef1564fb277ac5a5b1e847af0c4cc03` |
| `perf_issue_case` | `36df8e6d17ae65b6ebc091ce06f337adde0dc92908f2b7428e1e03a38d348ebd` | `aa47084a0f7556fd963588bb333d61a9bf7590aa4037b3c98d66af8d58e9759d` |
| `publication_gate` | `d3b5ac855f57e977d21d50b3fcc0eb2eb4f113bb3db7734681f5e4f404fe0f59` | `8fb51a9f705d25ceca3f7789b7ffa1b5236ab2e7fb9fd7d3f813e1c528fd2858` |
| `cpu-followup-mwe` | `b7220550ab321362afccadb4854408bfc2596fc0a92bf618d0476658e40f4490` | `a1b06d0d468482eb1e92348fe7380151204c08d1307c743a6a659263c989c918` |

## Harvest command

```sh
cd "$WORKDIR"
python3 scripts/harvest.py --results results --rows scripts/rows.csv --out-prefix harvested-11207-11208
```

## Files

- `harvested-11207-11208-rows.tsv` — 4,120 raw launch rows (5 `before` + 5 `after` per frozen row) with per-row MHz stats, host/CPU metadata, and binary SHA-256.
- `harvested-11207-11208-summary.tsv` — 412 paired median summary rows (`before` vs `after`, ratios, delta %, MHz medians).
- `harvested-11207-11208-table.md` — full 412-row Markdown comparison table.
- `jobs.tsv` — Slurm job ledger with final states, exit codes, and runtimes (`11190`, `11191`, `11192`, `11193`, `11207`, `11208`).
- `events.log` — job exit events log.
- `logs/` — sanitized Slurm stdout/stderr logs and build metadata (`build-before.11190.log`, `build-before.meta.txt`, `build-after.11191.log`, `build-after.meta.txt`, `cell-1t.11192.log`, `cell-threaded.11193.log`, `cell-1t.11207.log`, `cell-threaded.11208.log`).
- `bin/{before,after}/*.sha256` — build binary SHA-256 checksums.
- `rows.csv`, `scripts/`, `harness/` — frozen row specification and execution harness.
