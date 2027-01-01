# p417.1 — T12 closing-gate rows on evo2 for tenferro-rs one-route (0edec2ca)

Quiet-host evo2 measurement of the T12 closing-gate cells (FFT, SVD, Cholesky;
10 alternating process launches per arm, BEFORE then AFTER) for
`tensor4all/tenferro-rs` at `redesign/one-route` head
`0edec2cab3abc6dd0b389f2231221c32a8b64c69` (AFTER) against
`1b426e72cb051c60ce54fc140260c2ec1cdd2e23` (BEFORE). The determinant cells were
dropped by the owner (no Det above n=64).

- **BEFORE (40-hex):** `1b426e72cb051c60ce54fc140260c2ec1cdd2e23` — previous
  `redesign/one-route` head, revision role `previous_head`. Binaries reused from
  the p403.4 build (Slurm job 10655, not rebuilt): FFT binary SHA-256
  `6c1073769c3e0643a303ca35fcedaeb17ee0686f57ad02ce3febf56f2733fd2f`,
  linalg binary SHA-256
  `0c771a488f23a6a21292a3b6ec4aaf63bcaf39e860ef204e6065baad1f56ce07`.
- **AFTER (40-hex):** `0edec2cab3abc6dd0b389f2231221c32a8b64c69` — PR head,
  revision role `pr_head`. FFT binary SHA-256
  `850e308cb99e2ec638de9865d79f22036c3e4d909deff8371d785e9b1811173a`,
  linalg binary SHA-256
  `84a568fe37a9a54085c23940c1b5ed8605afbaea2f64a94fb317190eecb58e6e`
  (built in Slurm job 10711).
- **FFT suite:** `crates/tenferro-one-route-fft/examples/cpu_overhead_gate.rs`
  in `tensor4all/tenferro-rs`; SHA-256
  `a041dc30ead97b079a30eeddd02f15d7e67f9aaae7203caeaa2dccb5b1232813` at both
  revisions.
- **Linalg suite:** `crates/tenferro-one-route-linalg/examples/cpu_overhead_gate.rs`
  in `tensor4all/tenferro-rs`; SHA-256
  `0f1293696296f431e4f09cb3997db7b3236dccbd4e44450c6eefad6764550de2` at both
  revisions.
- **Host:** `EVO-X2` (AMD RYZEN AI MAX+ 395 w/ Radeon 8060S), `nproc` 16,
  governor `performance`, boost `0`, `scaling_max_freq` 3000000 kHz, Slurm
  partition `perf`, `--exclusive`, 16 CPUs (0-15), measured CPU 0, observer
  CPU 8. Observed MHz: the per-cell summary columns (median of launch
  medians / min of launch medians) span 2974.0-2984.2 / 2971.3-2978.4; across the
  per-launch rows `mhz_median` spans 2971.3-2986.8 and `mhz_min` spans
  2969.1-2985.6 on 179/180 rows, plus 2000.0 on FFT n=4 BEFORE launch-2 (two
  initial ramp-up samples).
- **Slurm job ids:** build-after 10711 (Nice 13000, 30 min); fft launches 10712
  (Nice 11000, 10 min, `afterok:10711`); linalg launches 10713 (Nice 11500,
  15 min, `afterok:10711`, `afterany:10712`). All COMPLETED, exit 0. Build
  toolchain: rustc 1.100.1 (20ddd0171 2026-11-25), cargo 1.100.1
  (3acc79c0c 2026-11-05).
- **Data folder on evo2:** `~/work/p417.1-t12-gate-0edec2ca/`.

## Gate criterion and result

Per-call overhead = median of 30 paired block differences (`ours - bare`)
against the bare arm in the same binary, one process, one thread, release
build, baseline target features, pinned to one allocated CPU. A/A control
requires median absolute paired difference <= `max(5 ns, 10% of bare median)`
or the result is `INVALID`; `INVALID` is never `PASS`. Ten process launches per
arm, alternating BEFORE and AFTER.

Cells: FFT n=4 (gate 60 ns), n=64, n=1024 (report-only); SVD n=2 (gate 200 ns),
n=8, n=32; Cholesky n=2 (gate 60 ns), n=8, n=32.

Result: all 180 harvested rows are valid (A/A control within limit) and every
launch exited 0.

- FFT `n = 4` (gate 60 ns): **PASS** in all 10 launches for both arms. BEFORE
  median 52.3 ns (50.7-56.6), AFTER median 51.6 ns (50.5-57.1).
- SVD `n = 2` (gate 200 ns): **FAIL** at the 200 ns gate in all 10 launches for
  both arms. BEFORE median 243.9 ns (216.0-256.6), AFTER median 222.3 ns
  (216.9-236.6). The owner accepted 232 ns as an exception for
  `tensor4all/tenferro-rs#3500`; the AFTER launch median (222.3 ns) is within
  that exception, though the upper launch reaches 236.6 ns.
- Cholesky `n = 2` (gate 60 ns): **FAIL** by the 60 ns gate. BEFORE median
  69.4 ns (40.6-77.1), 3/10 launches PASS; AFTER median 61.8 ns (44.6-75.4),
  5/10 launches PASS.
- Report-only rows (medians of launch medians, BEFORE -> AFTER): FFT n=64
  45.5 -> 44.3 ns, FFT n=1024 1.7 -> -2.5 ns, SVD n=8 252.7 -> 236.0 ns,
  SVD n=32 247.2 -> 194.1 ns, Cholesky n=8 67.0 -> 81.2 ns, Cholesky n=32
  -93.5 -> -101.2 ns.

## Launch summary per arm (10 process launches per arm, alternating)

| suite | row | arm | launches | ours med ns | bare med ns | diff med ns | diff min ns | diff max ns | PASS | FAIL | INVALID | MHz med/min |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| fft | fft n=4 | BEFORE | 10 | 73.8 | 21.5 | 52.3 | 50.7 | 56.6 | 10 | 0 | 0 | 2981.4/2971.3 |
| fft | fft n=64 | BEFORE | 10 | 142.4 | 97.5 | 45.5 | 41.9 | 49.4 | 0 | 0 | 0 | 2983.2/2976.8 |
| fft | fft n=1024 | BEFORE | 10 | 2041.7 | 2039.7 | 1.7 | -31.4 | 31.1 | 0 | 0 | 0 | 2984.2/2976.3 |
| linalg | svd n=2 | BEFORE | 10 | 1583.8 | 1337.8 | 243.9 | 216.0 | 256.6 | 0 | 10 | 0 | 2976.0/2974.9 |
| linalg | svd n=8 | BEFORE | 10 | 6156.6 | 5900.4 | 252.7 | 227.9 | 291.4 | 0 | 0 | 0 | 2975.9/2974.5 |
| linalg | svd n=32 | BEFORE | 10 | 50205.8 | 49959.4 | 247.2 | 162.8 | 421.5 | 0 | 0 | 0 | 2975.7/2974.1 |
| linalg | cholesky n=2 | BEFORE | 10 | 301.2 | 232.3 | 69.4 | 40.6 | 77.1 | 3 | 7 | 0 | 2975.6/2974.0 |
| linalg | cholesky n=8 | BEFORE | 10 | 482.2 | 416.4 | 67.0 | 37.0 | 81.1 | 0 | 0 | 0 | 2975.1/2974.3 |
| linalg | cholesky n=32 | BEFORE | 10 | 1986.9 | 2077.8 | -93.5 | -128.0 | -35.1 | 0 | 0 | 0 | 2974.1/2973.0 |
| fft | fft n=4 | AFTER | 10 | 73.1 | 21.5 | 51.6 | 50.5 | 57.1 | 10 | 0 | 0 | 2980.2/2974.0 |
| fft | fft n=64 | AFTER | 10 | 141.3 | 96.7 | 44.3 | 43.3 | 51.1 | 0 | 0 | 0 | 2982.7/2977.4 |
| fft | fft n=1024 | AFTER | 10 | 2036.7 | 2036.5 | -2.5 | -20.1 | 34.5 | 0 | 0 | 0 | 2983.4/2978.4 |
| linalg | svd n=2 | AFTER | 10 | 1552.2 | 1332.3 | 222.3 | 216.9 | 236.6 | 0 | 10 | 0 | 2976.0/2975.3 |
| linalg | svd n=8 | AFTER | 10 | 6173.2 | 5951.2 | 236.0 | 153.1 | 320.1 | 0 | 0 | 0 | 2975.6/2975.0 |
| linalg | svd n=32 | AFTER | 10 | 49453.4 | 49285.8 | 194.1 | -102.2 | 322.5 | 0 | 0 | 0 | 2975.4/2975.0 |
| linalg | cholesky n=2 | AFTER | 10 | 302.5 | 244.0 | 61.8 | 44.6 | 75.4 | 5 | 5 | 0 | 2975.2/2974.8 |
| linalg | cholesky n=8 | AFTER | 10 | 497.2 | 420.6 | 81.2 | 46.3 | 106.2 | 0 | 0 | 0 | 2975.2/2974.3 |
| linalg | cholesky n=32 | AFTER | 10 | 1969.4 | 2069.8 | -101.2 | -171.4 | -28.4 | 0 | 0 | 0 | 2974.0/2972.5 |

`rows.tsv` has one row per launch x cell x arm (180 rows) with the full
recorder columns; `rows.csv` is the same data in CSV and `table.md` is the
harvest table. Raw per-launch records are in `results/fft-launches-10712/` and
`results/linalg-launches-10713/` (`before`/`after` x `launch-1..10`, each with
`freq.txt`, `meta.txt`, `rows.tsv`, `rows.csv`; the raw per-launch logs are
omitted from the PR, only the sanitized Slurm job logs in `logs/` are kept).
The arm-level summary files live alongside them:
`results/{fft-launches-10712,linalg-launches-10713}/summary-arms.tsv` and
`before|after/{summary.tsv,launches-diff.tsv}`. The build and launch
scripts are in `scripts/`, sanitized Slurm logs in `logs/`, the job table in
`jobs.tsv` and job outcomes in `events.log`. No binaries are included;
`binary_sha256` in the per-launch `meta.txt` and logs is retained.
