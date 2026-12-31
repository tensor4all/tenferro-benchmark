# p403.1 — evo2 FFT overhead gate for tenferro-rs#3499

Quiet-host evo2 measurement of the one-route FFT CPU-overhead gate for
`tensor4all/tenferro-rs#3499` at the approved head
`8c298b1bd0578d2e2d333c9ac039989686519af8` (before
`0f840eee3eee9ed93be43c306695b778ff4817eb`).

- **BEFORE (40-hex):** `0f840eee3eee9ed93be43c306695b778ff4817eb` — PR base
  (`redesign/one-route`), revision role `pr_base`; binary SHA-256
  `22f4b89622f969d31cf39e887711a87b148f3b0fd3c5c66853351215285daa0a`.
- **AFTER (40-hex):** `8c298b1bd0578d2e2d333c9ac039989686519af8` — PR #3499 head,
  revision role `pr_head`; binary SHA-256
  `883619284a7978ebd6c1f1570588ec01bc6374c4bc2633f7512a9cbfbd574af3`.
- **Suite:** `crates/tenferro-one-route-fft/examples/cpu_overhead_gate.rs` in
  `tensor4all/tenferro-rs`; SHA-256
  `a041dc30ead97b079a30eeddd02f15d7e67f9aaae7203caeaa2dccb5b1232813` at both
  revisions.
- **Host:** `EVO-X2` (Ryzen AI MAX+ 395), `nproc` 16, governor `performance`,
  boost `0`, Slurm partition `perf`, `--exclusive`, 16 CPUs, 29000M.
- **Slurm job ids:** build 10389 (BEFORE), build 10390 (AFTER); cells
  before-r1 10391, after-r1 10392, before-r2 10393, after-r2 10394 (all
  COMPLETED, exit 0).
- **Data folder on evo2:** `~/work/p403.1-fft-3499-8c298b1b/`.

## Gate criterion and result

Per-call overhead = median of 30 paired block differences (`ours - bare`)
against the bare arm in the same binary, one process, one thread, release
build, baseline target features, pinned to one allocated CPU. A/A control
requires median absolute paired difference <= `max(5 ns, 10% of bare median)`
or the result is `INVALID`; `INVALID` is never `PASS`.

- FFT `n = 4` (one output): diff <= 60 ns.
- FFT `n = 64` and `n = 1024`: report-only.

Result: **FAIL** on the `n = 4` gate criterion in both rounds and on both
sides; every row is valid (A/A control within limit).

- `n = 4`: BEFORE 226.02 ns (r1) and 249.45 ns (r2); AFTER 214.65 ns (r1) and
  204.94 ns (r2), all FAIL against the 60 ns limit. The change lowers the
  `n = 4` overhead slightly (ratio AFTER/BEFORE 0.9497 in r1, 0.8216 in r2)
  but leaves it more than 3x over the gate.
- `n = 64` (report-only): BEFORE 241.13/265.26 ns, AFTER 222.55/215.29 ns.
- `n = 1024` (report-only): BEFORE 280.45/283.45 ns, AFTER 295.95/285.95 ns.

Per-cell harvested results (overhead = `ours - bare`, median ns):

| side | revision_role | round | n | job | ours ns | bare ns | diff ns | A/A abs (limit) | valid | allocs ours/bare | MHz med/min | gate |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | --- |
| BEFORE | pr_base | r1 | 4 | 10391 | 247.62 | 21.58 | 226.02 | 0.34 (5.00) | true | 0.00/1.00 | 2975.9/2967.0 | FAIL |
| BEFORE | pr_base | r1 | 64 | 10391 | 338.59 | 97.50 | 241.13 | 0.17 (9.75) | true | 0.00/1.00 | 2972.8/2964.9 | REPORT |
| BEFORE | pr_base | r1 | 1024 | 10391 | 2314.45 | 2034.90 | 280.45 | 8.55 (203.49) | true | 0.00/1.00 | 2973.2/2971.1 | REPORT |
| BEFORE | pr_base | r2 | 4 | 10393 | 271.04 | 21.49 | 249.45 | 0.33 (5.00) | true | 0.00/1.00 | 2982.4/2979.9 | FAIL |
| BEFORE | pr_base | r2 | 64 | 10393 | 363.72 | 98.06 | 265.26 | 0.83 (9.81) | true | 0.00/1.00 | 2984.0/2982.2 | REPORT |
| BEFORE | pr_base | r2 | 1024 | 10393 | 2354.45 | 2071.90 | 283.45 | 9.05 (207.19) | true | 0.00/1.00 | 2985.3/2984.5 | REPORT |
| AFTER | pr_head | r1 | 4 | 10392 | 236.19 | 21.51 | 214.65 | 0.34 (5.00) | true | 0.00/1.00 | 2980.4/2971.8 | FAIL |
| AFTER | pr_head | r1 | 64 | 10392 | 320.49 | 98.10 | 222.55 | 0.27 (9.81) | true | 0.00/1.00 | 2975.3/2967.0 | REPORT |
| AFTER | pr_head | r1 | 1024 | 10392 | 2333.90 | 2034.95 | 295.95 | 2.55 (203.50) | true | 0.00/1.00 | 2976.3/2967.5 | REPORT |
| AFTER | pr_head | r2 | 4 | 10394 | 226.62 | 21.52 | 204.94 | 0.34 (5.00) | true | 0.00/1.00 | 2978.8/2977.9 | FAIL |
| AFTER | pr_head | r2 | 64 | 10394 | 312.76 | 97.60 | 215.29 | 0.27 (9.76) | true | 0.00/1.00 | 2980.7/2979.8 | REPORT |
| AFTER | pr_head | r2 | 1024 | 10394 | 2328.40 | 2041.95 | 285.95 | 13.45 (204.20) | true | 0.00/1.00 | 2981.7/2980.8 | REPORT |

Ratio = AFTER / BEFORE on `diff_median_ns` (ours - bare overhead); < 1 means
AFTER has lower overhead (gain).

| round | n | BEFORE diff ns | AFTER diff ns | ratio after/before |
| --- | ---: | ---: | ---: | ---: |
| r1 | 4 | 226.02 | 214.65 | 0.9497 |
| r1 | 64 | 241.13 | 222.55 | 0.9229 |
| r1 | 1024 | 280.45 | 295.95 | 1.0553 |
| r2 | 4 | 249.45 | 204.94 | 0.8216 |
| r2 | 64 | 265.26 | 215.29 | 0.8116 |
| r2 | 1024 | 283.45 | 285.95 | 1.0088 |

`rows.tsv` has one row per round x length (12 rows) with the full recorder
columns; `rows.csv` is the same data in CSV and `table.md` is the harvest
table. Raw per-cell records are in `results/` (`before-r1-10391`,
`after-r1-10392`, `before-r2-10393`, `after-r2-10394`) and the Slurm job table
is `jobs.tsv`.
