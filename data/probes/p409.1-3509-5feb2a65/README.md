# p409.1 — evo2 FFT overhead gate for tenferro-rs#3509

Quiet-host evo2 measurement of the one-route FFT CPU-overhead gate for
`tensor4all/tenferro-rs#3509` at head
`5feb2a65dc722546d0a9ab1a729637d2b41672d3` (before
`852e153543f4d67661506349fbd751490773650c`).

- **BEFORE (40-hex):** `852e153543f4d67661506349fbd751490773650c` — PR base
  (`redesign/one-route`), revision role `pr_base`; binary SHA-256
  `e3fba991e8f87d4dd7a9656efda3cc83585d6965995a05566e5c41ce36871c69`
  (reused from the p408.1 build, Slurm job 10469).
- **AFTER (40-hex):** `5feb2a65dc722546d0a9ab1a729637d2b41672d3` — PR #3509
  head, revision role `pr_head`; binary SHA-256
  `e0325a44f6f68e47197c800b8a9a0816818b78834d86714682e3b2e547b356c5`
  (Slurm build job 10513).
- **Suite:** `crates/tenferro-one-route-fft/examples/cpu_overhead_gate.rs` in
  `tensor4all/tenferro-rs`; SHA-256
  `a041dc30ead97b079a30eeddd02f15d7e67f9aaae7203caeaa2dccb5b1232813` at both
  revisions.
- **Host:** `EVO-X2` (Ryzen AI MAX+ 395), `nproc` 16, governor `performance`,
  boost `0`, Slurm partition `perf`, `--exclusive`, 16 CPUs.
- **Slurm job ids:** build 10469 (BEFORE, reused from p408.1), build 10513
  (AFTER); cell 10515, four runs in ABBA order: before-r1, after-r1,
  after-r2, before-r2 (all COMPLETED, exit 0).
- **Data folder on evo2:** `~/work/p409.1-3509/`.

## Gate criterion and result

Per-call overhead = median of 30 paired block differences (`ours - bare`)
against the bare arm in the same binary, one process, one thread, release
build, baseline target features, pinned to one allocated CPU. A/A control
requires median absolute paired difference <= `max(5 ns, 10% of bare median)`
or the result is `INVALID`; `INVALID` is never `PASS`.

- FFT `n = 4` (one output): diff <= 60 ns.
- FFT `n = 64` and `n = 1024`: report-only.

Result: **PASS** on the `n = 4` gate criterion in both rounds; every row is
valid (A/A control within limit).

- `n = 4`: AFTER 51.52 ns (r1) and 52.92 ns (r2), both within the 60 ns
  limit. BEFORE was 64.27 ns (r1) and 63.74 ns (r2), FAIL; ratio AFTER/BEFORE
  0.8016 in r1 and 0.8302 in r2.
- `n = 64` (report-only): BEFORE 55.60/58.03 ns, AFTER 44.57/43.67 ns.
- `n = 1024` (report-only): BEFORE 16.50/-58.00 ns, AFTER -3.00/-8.00 ns.

Per-cell harvested results (overhead = `ours - bare`, median ns):

| side | revision_role | round | n | job | ours ns | bare ns | diff ns | A/A abs (limit) | valid | allocs ours/bare | MHz med/min | gate |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | --- |
| BEFORE | pr_base | r1 | 4 | 10515 | 85.80 | 21.52 | 64.27 | 0.34 (5.00) | true | 0.00/1.00 | 2977.5/2974.2 | FAIL |
| BEFORE | pr_base | r1 | 64 | 10515 | 153.33 | 98.10 | 55.60 | 0.50 (9.81) | true | 0.00/1.00 | 2980.9/2975.9 | REPORT |
| BEFORE | pr_base | r1 | 1024 | 10515 | 2056.95 | 2043.95 | 16.50 | 7.00 (204.40) | true | 0.00/1.00 | 2982.4/2971.3 | REPORT |
| AFTER | pr_head | r1 | 4 | 10515 | 73.11 | 21.52 | 51.52 | 0.34 (5.00) | true | 0.00/1.00 | 2972.5/2966.1 | PASS |
| AFTER | pr_head | r1 | 64 | 10515 | 141.86 | 96.76 | 44.57 | 0.33 (9.68) | true | 0.00/1.00 | 2981.3/2977.9 | REPORT |
| AFTER | pr_head | r1 | 1024 | 10515 | 2028.45 | 2033.40 | -3.00 | 9.05 (203.34) | true | 0.00/1.00 | 2982.7/2982.0 | REPORT |
| BEFORE | pr_base | r2 | 4 | 10515 | 85.28 | 21.50 | 63.74 | 0.34 (5.00) | true | 0.00/1.00 | 2978.8/2977.7 | FAIL |
| BEFORE | pr_base | r2 | 64 | 10515 | 155.30 | 97.76 | 58.03 | 0.30 (9.78) | true | 0.00/1.00 | 2980.1/2979.3 | REPORT |
| BEFORE | pr_base | r2 | 1024 | 10515 | 2039.95 | 2098.45 | -58.00 | 2.05 (209.84) | true | 0.00/1.00 | 2982.7/2981.5 | REPORT |
| AFTER | pr_head | r2 | 4 | 10515 | 74.42 | 21.50 | 52.92 | 0.34 (5.00) | true | 0.00/1.00 | 2979.1/2977.4 | PASS |
| AFTER | pr_head | r2 | 64 | 10515 | 140.66 | 97.70 | 43.67 | 0.27 (9.77) | true | 0.00/1.00 | 2981.4/2978.1 | REPORT |
| AFTER | pr_head | r2 | 1024 | 10515 | 2041.95 | 2046.90 | -8.00 | 4.00 (204.69) | true | 0.00/1.00 | 2982.3/2976.5 | REPORT |

Ratio = AFTER / BEFORE on `diff_median_ns` (ours - bare overhead); < 1 means
AFTER has lower overhead (gain).

| round | n | BEFORE diff ns | AFTER diff ns | ratio after/before |
| --- | ---: | ---: | ---: | ---: |
| r1 | 4 | 64.27 | 51.52 | 0.8016 |
| r1 | 64 | 55.60 | 44.57 | 0.8016 |
| r1 | 1024 | 16.50 | -3.00 | -0.1818 |
| r2 | 4 | 63.74 | 52.92 | 0.8302 |
| r2 | 64 | 58.03 | 43.67 | 0.7525 |
| r2 | 1024 | -58.00 | -8.00 | 0.1379 |

`rows.tsv` has one row per round x length (12 rows) with the full recorder
columns; `rows.csv` is the same data in CSV and `table.md` is the harvest
table. Raw per-cell records are in `results/` (`3509-before-r1-10515`,
`3509-after-r1-10515`, `3509-after-r2-10515`, `3509-before-r2-10515`) and the
Slurm job table is `jobs.tsv`.
