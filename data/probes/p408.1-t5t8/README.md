# p408.1 — evo2 FFT overhead gate rows for tenferro-rs#3503, #3506, #3507, #3505 (T5–T8)

Quiet-host evo2 measurement of the one-route FFT CPU-overhead gate for the
one-route stage 2 T5–T8 pull requests of `tensor4all/tenferro-rs`:

- T5 `tensor4all/tenferro-rs#3503`
- T6 `tensor4all/tenferro-rs#3506`
- T7 `tensor4all/tenferro-rs#3507`
- T8 `tensor4all/tenferro-rs#3505`

## Revisions

- **BEFORE (40-hex):** `852e153543f4d67661506349fbd751490773650c` — PR base
  (`redesign/one-route`), revision role `pr_base`.
- **T5 AFTER (40-hex):** `a1b3a9a58fa30c9ee12f5c9e8687414c833f95d9` — PR #3503
  head, revision role `pr_head`.
- **T6 AFTER (40-hex):** `b5a9d12c4b0b66f77633019e179521be7a743311` — PR #3506
  head, revision role `pr_head`.
- **T7 AFTER (40-hex):** `52672354682564148bc4157bcf63cd8487ddaea9` — PR #3507
  head, revision role `pr_head`.
- **T8 AFTER (40-hex):** `e1c0b57cb63a7b631cefbdffe548e87090bad6d2` — PR #3505
  head, revision role `pr_head`.

## Binary identity (A/A measurement)

All five builds — BEFORE `852e1535` and the T5, T6, T7, T8 heads — produced the
identical gate binary, SHA-256
`e3fba991e8f87d4dd7a9656efda3cc83585d6965995a05566e5c41ce36871c69`
(`binary_sha256` in every `results/*/meta.txt`). The T5–T8 diffs only add
`tenferro-ops` code, which the FFT gate example does not link, so every
BEFORE/AFTER pair here is an A/A measurement of one binary. In particular the
T5 AFTER/BEFORE ratios below are an A/A control, not a code effect.

## Suite and host

- **Suite:** `crates/tenferro-one-route-fft/examples/cpu_overhead_gate.rs` in
  `tensor4all/tenferro-rs`; SHA-256
  `a041dc30ead97b079a30eeddd02f15d7e67f9aaae7203caeaa2dccb5b1232813` at all
  five revisions.
- **Host:** `EVO-X2` (Ryzen AI MAX+ 395), `nproc` 16, governor `performance`,
  boost `0`, `scaling_max_freq` 3000000, Slurm partition `perf`, `--exclusive`,
  16 CPUs (29000M). Measured on CPU 0, observer on CPU 1; MHz medians
  2970–2984 in every cell.
- **Slurm job ids:** builds 10469 (BEFORE), 10470 (T5), 10473 (T6), 10474 (T7),
  10477 (T8); cells 10484 (T5 first pass), 10485 (T6), 10486 (T7), 10487 (T8),
  10544 (T5 repeat, four rounds before/after/after/before). All listed jobs
  COMPLETED, exit 0. An earlier T5 repeat job 10521 exited before measuring
  (a 54-hex BEFORE revision in the first script); its replacement is 10544.
- **Data folder on evo2:** `~/work/p408.1-t5t8/`.

## Gate criterion and results

Per-call overhead = median of 30 paired block differences (`ours - bare`)
against the bare arm in the same binary, one process, one thread, release
build, baseline target features, pinned to one allocated CPU. A/A control
requires median absolute paired difference <= `max(5 ns, 10% of bare median)`
or the result is `INVALID`; `INVALID` is never `PASS`.

- FFT `n = 4` (one output): diff <= 60 ns.
- FFT `n = 64` and `n = 1024`: report-only.

Every row in every cell is valid (A/A control within limit).

**Absolute `n = 4` gate: FAIL** for T5, T6, T7 and T8; AFTER is 63.27–64.76 ns,
over the 60 ns limit by 3–5 ns, the same band as BEFORE (63.18–76.47 ns). This
is expected because all five builds are the same binary (see above).

**Regression check vs BEFORE: PASS** — no T5–T8 head raises the FFT overhead
above the BEFORE band; all ratios are near 1 (T5 repeat 1.001, T6 0.969,
T7 0.964, T8 0.906 including a noisy BEFORE r1 of 76.47 ns).

### T5 (#3503) — first pass 10484 and repeat 10544

The first T5 cell 10484 gave `n = 4` AFTER 68.25 ns (r1) and 77.12 ns (r2)
against BEFORE 63.79/63.84 ns on the same binary — noise on one run. The
four-round repeat job 10544 (8 cells, before/after/after/before ×2) is the
recorded T5 table:

| round | side | n=4 ours ns | n=4 bare ns | n=4 diff ns | A/A abs (limit) | valid | MHz med/min | gate |
| --- | --- | ---: | ---: | ---: | ---: | :---: | ---: | --- |
| 1 | BEFORE | 85.77 | 21.59 | 64.16 | 0.35 (5.00) | true | 2969.7/2967.7 | FAIL |
| 1 | AFTER | 85.87 | 21.56 | 64.25 | 0.35 (5.00) | true | 2971.7/2968.9 | FAIL |
| 2 | BEFORE | 84.76 | 21.56 | 63.18 | 0.35 (5.00) | true | 2971.8/2970.6 | FAIL |
| 2 | AFTER | 85.43 | 21.54 | 63.81 | 0.34 (5.00) | true | 2972.1/2971.6 | FAIL |
| 3 | BEFORE | 85.57 | 21.56 | 64.03 | 0.35 (5.00) | true | 2971.8/2970.1 | FAIL |
| 3 | AFTER | 84.86 | 21.54 | 63.27 | 0.35 (5.00) | true | 2973.2/2969.1 | FAIL |
| 4 | BEFORE | 85.56 | 21.56 | 63.98 | 0.34 (5.00) | true | 2971.8/2969.2 | FAIL |
| 4 | AFTER | 85.88 | 21.56 | 64.28 | 0.35 (5.00) | true | 2970.4/2969.4 | FAIL |

T5 four-round repeat ratio (AFTER / BEFORE on `diff_median_ns`):

| round | BEFORE diff ns | AFTER diff ns | ratio after/before |
| --- | ---: | ---: | ---: |
| 1 | 64.16 | 64.25 | 1.0014 |
| 2 | 63.18 | 63.81 | 1.0100 |
| 3 | 64.03 | 63.27 | 0.9881 |
| 4 | 63.98 | 64.28 | 1.0047 |
| **4-round** | **mean 63.84 (median 64.01)** | **mean 63.90 (median 64.03)** | **1.0010 (1.0004)** |

The repeat confirms the T5 pair is an A/A measurement (same binary, ratio
1.001) and that 10484's 68/77 ns was noise.

Report-only T5 repeat lengths (`n = 64`, `n = 1024`): all valid; `n = 64` diff
53.23–57.06 ns, `n = 1024` diff −18.95 to +28.05 ns (see `table.md`).

### T6 (#3506) — cell 10485

| round | side | n=4 ours ns | n=4 bare ns | n=4 diff ns | A/A abs (limit) | valid | MHz med/min | gate |
| --- | --- | ---: | ---: | ---: | ---: | :---: | ---: | --- |
| 1 | BEFORE | 87.36 | 21.52 | 65.81 | 0.34 (5.00) | true | 2976.6/2975.8 | FAIL |
| 1 | AFTER | 85.56 | 21.51 | 64.03 | 0.34 (5.00) | true | 2979.0/2973.9 | FAIL |
| 2 | BEFORE | 87.38 | 21.51 | 65.89 | 0.34 (5.00) | true | 2979.2/2976.7 | FAIL |
| 2 | AFTER | 85.11 | 21.52 | 63.54 | 0.35 (5.00) | true | 2977.9/2975.9 | FAIL |

Ratio AFTER/BEFORE: r1 0.9730, r2 0.9643; two-round mean 65.85 → 63.79 ns
(0.9686). Report-only `n = 64` 54.70/55.17 ns; `n = 1024` 11.50/−7.00 ns.

### T7 (#3507) — cell 10486

| round | side | n=4 ours ns | n=4 bare ns | n=4 diff ns | A/A abs (limit) | valid | MHz med/min | gate |
| --- | --- | ---: | ---: | ---: | ---: | :---: | ---: | --- |
| 1 | BEFORE | 90.44 | 21.49 | 68.96 | 0.34 (5.00) | true | 2979.7/2976.5 | FAIL |
| 1 | AFTER | 85.09 | 21.52 | 63.56 | 0.35 (5.00) | true | 2978.1/2976.7 | FAIL |
| 2 | BEFORE | 85.63 | 21.52 | 64.11 | 0.22 (5.00) | true | 2978.0/2975.5 | FAIL |
| 2 | AFTER | 86.29 | 21.52 | 64.76 | 0.34 (5.00) | true | 2977.3/2973.9 | FAIL |

Ratio AFTER/BEFORE: r1 0.9217, r2 1.0101; two-round mean 66.54 → 64.16 ns
(0.9643). Report-only `n = 64` 55.70/55.07 ns; `n = 1024` −3.50/15.45 ns.

### T8 (#3505) — cell 10487

| round | side | n=4 ours ns | n=4 bare ns | n=4 diff ns | A/A abs (limit) | valid | MHz med/min | gate |
| --- | --- | ---: | ---: | ---: | ---: | :---: | ---: | --- |
| 1 | BEFORE | 98.03 | 21.53 | 76.47 | 0.34 (5.00) | true | 2976.1/2962.5 | FAIL |
| 1 | AFTER | 85.59 | 21.52 | 63.98 | 0.35 (5.00) | true | 2976.5/2959.8 | FAIL |
| 2 | BEFORE | 86.25 | 21.50 | 64.74 | 0.34 (5.00) | true | 2979.9/2978.5 | FAIL |
| 2 | AFTER | 85.47 | 21.49 | 63.97 | 0.35 (5.00) | true | 2982.2/2980.2 | FAIL |

Ratio AFTER/BEFORE: r1 0.8367 (BEFORE r1 is a 76.47 ns outlier), r2 0.9881;
two-round mean 70.61 → 63.98 ns (0.9061). Report-only `n = 64` 54.23/53.76 ns;
`n = 1024` −27.00/−7.95 ns.

## Files

`rows.tsv` has one row per cell × length (72 rows) with the full recorder
columns; `rows.csv` is the same data in CSV and `table.md` is the harvest
table. Raw per-cell records are in `results/` (`<head>-<side>-r<round>-<job>`,
24 cells: T5 first pass 10484 and repeat 10544, T6 10485, T7 10486, T8 10487);
the Slurm job table is `jobs.tsv`. `meta.txt` files keep every recorder field
except `binary_path`, which is omitted; `binary_sha256` is retained.
