# p406.1 — evo2 FFT overhead gate for tenferro-rs#3504

Quiet-host evo2 measurement of the one-route FFT CPU-overhead gate for
`tensor4all/tenferro-rs#3504`.

- **BEFORE (40-hex):** `0f840eee3eee9ed93be43c306695b778ff4817eb` — PR base
  (`redesign/one-route`), revision role `pr_base`.
- **AFTER (40-hex):** `24671b097c0d3ca0a9d8e33accb69f0d4c42a96b` — PR #3504 head,
  revision role `pr_head`.
- **Suite:** `crates/tenferro-one-route-fft/examples/cpu_overhead_gate.rs` in
  `tensor4all/tenferro-rs`; SHA-256
  `a041dc30ead97b079a30eeddd02f15d7e67f9aaae7203caeaa2dccb5b1232813` at both
  revisions.
- **Host:** `EVO-X2` (Ryzen AI MAX+ 395), `nproc` 16, governor `performance`,
  boost `0`, Slurm partition `perf`, `--exclusive`, 16 CPUs.
- **Slurm job ids:** build 10396 (BEFORE), build 10397 (AFTER); cells
  before-r1 10398, after-r1 10399, before-r2 10400, after-r2 10401 (all
  COMPLETED, exit 0).
- **Data folder on evo2:** `~/work/p406.1-3504-24671b09/`.

## Gate criterion and result

Per-call overhead = median of 30 paired block differences (`ours - bare`)
against the bare arm in the same binary, one process, one thread, release
build, baseline target features, pinned to one allocated CPU. A/A control
requires median absolute paired difference <= `max(5 ns, 10% of bare median)`
or the result is `INVALID`; `INVALID` is never `PASS`.

- FFT `n = 4` (one output): diff <= 60 ns.
- FFT `n = 64` and `n = 1024`: report-only.

Result: **FAIL** on the `n = 4` gate criterion in both rounds; every row is
valid (A/A control within limit).

- `n = 4`: r1 63.30 ns (limit 60 ns) FAIL; r2 63.03 ns (limit 60 ns) FAIL.
  Both rounds are over the 60 ns limit by about 3 ns. BEFORE was 224.70 ns
  (r1) and 218.48 ns (r2), so the change removes most of the overhead but does
  not reach the gate.
- `n = 64` (report-only): BEFORE 243.93/237.93 ns, AFTER 56.03/55.76 ns.
- `n = 1024` (report-only): BEFORE 326.05/266.05 ns, AFTER 20.95/-8.00 ns.

Per-cell harvested results (overhead = `ours - bare`, median ns):

| side | revision_role | round | n | job | ours ns | bare ns | diff ns | A/A abs (limit) | valid | allocs ours/bare | MHz med/min | gate |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | --- |
| BEFORE | pr_base | r1 | 4 | 10398 | 246.30 | 21.60 | 224.70 | 0.33 (5.00) | true | 0.00/1.00 | 2968.4/2961.2 | FAIL |
| BEFORE | pr_base | r1 | 64 | 10398 | 340.79 | 97.16 | 243.93 | 0.23 (9.72) | true | 0.00/1.00 | 2966.8/2962.7 | REPORT |
| BEFORE | pr_base | r1 | 1024 | 10398 | 2363.95 | 2038.95 | 326.05 | 8.95 (203.90) | true | 0.00/1.00 | 2967.9/2965.4 | REPORT |
| BEFORE | pr_base | r2 | 4 | 10400 | 240.04 | 21.53 | 218.48 | 0.33 (5.00) | true | 0.00/1.00 | 2974.0/2966.5 | FAIL |
| BEFORE | pr_base | r2 | 64 | 10400 | 335.49 | 97.80 | 237.93 | 0.27 (9.78) | true | 0.00/1.00 | 2981.3/2974.5 | REPORT |
| BEFORE | pr_base | r2 | 1024 | 10400 | 2320.95 | 2056.45 | 266.05 | 19.50 (205.64) | true | 0.00/1.00 | 2965.7/2963.8 | REPORT |
| AFTER | pr_head | r1 | 4 | 10399 | 84.95 | 21.56 | 63.30 | 0.34 (5.00) | true | 0.00/1.00 | 2974.2/2000.0 | FAIL |
| AFTER | pr_head | r1 | 64 | 10399 | 153.76 | 98.00 | 56.03 | 0.20 (9.80) | true | 0.00/1.00 | 2977.9/2959.1 | REPORT |
| AFTER | pr_head | r1 | 1024 | 10399 | 2073.45 | 2054.90 | 20.95 | 16.05 (205.49) | true | 0.00/1.00 | 2967.1/2963.7 | REPORT |
| AFTER | pr_head | r2 | 4 | 10401 | 84.57 | 21.50 | 63.03 | 0.34 (5.00) | true | 0.00/1.00 | 2980.7/2980.1 | FAIL |
| AFTER | pr_head | r2 | 64 | 10401 | 153.36 | 97.73 | 55.76 | 0.20 (9.77) | true | 0.00/1.00 | 2983.0/2978.8 | REPORT |
| AFTER | pr_head | r2 | 1024 | 10401 | 2027.95 | 2039.45 | -8.00 | 11.45 (203.95) | true | 0.00/1.00 | 2982.8/2979.8 | REPORT |

Ratio = AFTER / BEFORE on `diff_median_ns` (ours - bare overhead); < 1 means
AFTER has lower overhead (gain).

| round | n | BEFORE diff ns | AFTER diff ns | ratio after/before |
| --- | ---: | ---: | ---: | ---: |
| r1 | 4 | 224.70 | 63.30 | 0.2817 |
| r1 | 64 | 243.93 | 56.03 | 0.2297 |
| r1 | 1024 | 326.05 | 20.95 | 0.0643 |
| r2 | 4 | 218.48 | 63.03 | 0.2885 |
| r2 | 64 | 237.93 | 55.76 | 0.2344 |
| r2 | 1024 | 266.05 | -8.00 | -0.0301 |

`rows.tsv` has one row per round x length (12 rows) with the full recorder
columns; `rows.csv` is the same data in CSV and `table.md` is the harvest
table. Raw per-cell records are in `results/` (`before-r1-10398`,
`after-r1-10399`, `before-r2-10400`, `after-r2-10401`) and the Slurm job table
is `jobs.tsv`.
