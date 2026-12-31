# p1.9 — evo2 FFT overhead gate for tenferro-rs#3503/#3505 at redesign/one-route f064be93

Quiet-host evo2 measurement of the one-route FFT CPU-overhead gate for
`tensor4all/tenferro-rs#3503` and `tensor4all/tenferro-rs#3505` on
`redesign/one-route`, four ABBA rounds (before/after/after/before ×2).

- **BEFORE (40-hex):** `852e153543f4d67661506349fbd751490773650c` —
  `redesign/one-route` base, revision role `pr_base`; binary SHA-256
  `e3fba991e8f87d4dd7a9656efda3cc83585d6965995a05566e5c41ce36871c69`.
- **AFTER (40-hex):** `f064be93e11de41e3bfd83d5aaa8773577bfc368` —
  `redesign/one-route`, revision role `pr_head`; binary SHA-256
  `e0325a44f6f68e47197c800b8a9a0816818b78834d86714682e3b2e547b356c5`
  (built in Slurm job 10571).
- **Suite:** `crates/tenferro-one-route-fft/examples/cpu_overhead_gate.rs` in
  `tensor4all/tenferro-rs`; SHA-256
  `a041dc30ead97b079a30eeddd02f15d7e67f9aaae7203caeaa2dccb5b1232813` at both
  revisions.
- **Host:** `EVO-X2` (Ryzen AI MAX+ 395), `nproc` 16, measured CPU 0, observer
  CPU 1, governor `performance`, boost `0`, `scaling_max_freq` 3000000
  (3.0 GHz cap), Slurm partition `perf`, `--exclusive`, 16 CPUs, 29000M.
  CPU MHz medians 2972.8–2978.1 across the 24 cells.
- **Slurm jobs:** build 10571 (`COMPLETED`, exit 0:0, Nice 13000,
  RunTime 00:02:25, TimeLimit 00:30:00); cell 10572 (`COMPLETED`, exit 0:0,
  Nice 11000, RunTime 00:00:26, TimeLimit 00:10:00, dependency
  `afterok:10571`), four rounds in ABBA order.

## Gate criterion and results

Per-call overhead = median of 30 paired block differences (`ours - bare`)
against the bare arm in the same binary, one process, one thread, release
build, baseline target features, pinned to one allocated CPU. A/A control
requires median absolute paired difference <= `max(5 ns, 10% of bare median)`
or the result is `INVALID`; `INVALID` is never `PASS`.

- FFT `n = 4` (one output): absolute gate limit 60 ns.
- FFT `n = 64` and `n = 1024`: report-only.

Every row in every cell is valid (A/A control within limit).

**Absolute `n = 4` gate: PASS AFTER, FAIL BEFORE.** AFTER is 51.93–52.79 ns,
within the 60 ns limit in all four rounds; BEFORE is 64.25–72.26 ns, over the
limit in all four rounds.

| round | side | n=4 ours ns | n=4 bare ns | n=4 diff ns | A/A abs (limit) | valid | MHz med/min | gate |
| --- | --- | ---: | ---: | ---: | ---: | :---: | ---: | --- |
| 1 | BEFORE | 92.70 | 22.55 | 70.22 | 0.70 (5.00) | true | 2974.4/2970.4 | FAIL |
| 1 | AFTER | 74.33 | 21.54 | 52.79 | 0.34 (5.00) | true | 2973.8/2972.1 | PASS |
| 2 | BEFORE | 93.78 | 21.52 | 72.26 | 0.35 (5.00) | true | 2977.5/2974.7 | FAIL |
| 2 | AFTER | 73.49 | 21.55 | 51.98 | 0.34 (5.00) | true | 2972.8/2970.8 | PASS |
| 3 | BEFORE | 86.12 | 21.56 | 64.46 | 0.36 (5.00) | true | 2974.0/2968.8 | FAIL |
| 3 | AFTER | 73.68 | 21.53 | 51.93 | 0.33 (5.00) | true | 2976.7/2975.4 | PASS |
| 4 | BEFORE | 85.76 | 21.52 | 64.25 | 0.34 (5.00) | true | 2977.2/2975.4 | FAIL |
| 4 | AFTER | 73.65 | 21.55 | 52.13 | 0.34 (5.00) | true | 2972.8/2970.3 | PASS |

Ratio AFTER/BEFORE on `diff_median_ns` (ours - bare overhead):

| round | BEFORE diff ns | AFTER diff ns | ratio after/before |
| --- | ---: | ---: | ---: |
| 1 | 70.22 | 52.79 | 0.7518 |
| 2 | 72.26 | 51.98 | 0.7193 |
| 3 | 64.46 | 51.93 | 0.8056 |
| 4 | 64.25 | 52.13 | 0.8114 |

Report-only lengths (all valid): `n = 64` AFTER 42.00–47.03 ns vs BEFORE
55.80–64.50 ns (ratios 0.6512–0.8300); `n = 1024` AFTER −22.55 to +25.50 ns
vs BEFORE −17.00 to +14.00 ns (both arms near zero overhead within noise).

## Files

`rows.tsv` has one row per round × length (24 rows) with the full recorder
columns; `rows.csv` is the same data in CSV and `table.md` is the harvest
table. Raw per-cell records are in `results/` (`fft-<side>-r<round>-10572`,
8 cells), job stdout logs are in `logs/` (with the local work-directory path
prefix removed), and the Slurm job table is `jobs.tsv`. `meta.txt` files keep
every recorder field except `binary_path`, which is omitted; `binary_sha256`
is retained.
