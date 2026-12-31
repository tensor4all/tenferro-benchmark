# p403.3 — evo2 FFT and linalg overhead gates for tenferro-rs#3500 at 437bf944

Quiet-host evo2 measurement of the one-route FFT and linalg CPU-overhead gates
for `tensor4all/tenferro-rs#3500` at `437bf944`, followed by ten separate
process launches of the AFTER linalg gate.

- **BEFORE (40-hex):** `852e153543f4d67661506349fbd751490773650c` —
  `redesign/one-route` base, revision role `pr_base`; FFT binary SHA-256
  `e3fba991e8f87d4dd7a9656efda3cc83585d6965995a05566e5c41ce36871c69`.
- **AFTER (40-hex):** `437bf9445ff8e20e4b43e5472e6d149142c85a69` —
  `redesign/one-route` PR #3500 head, revision role `pr_head`; FFT binary
  SHA-256 `6c1073769c3e0643a303ca35fcedaeb17ee0686f57ad02ce3febf56f2733fd2f`,
  linalg binary SHA-256
  `cd3caae03bf104045cc576e4c3dbc2041ad9bf5c1a149ef7cee8905bdfa64e41`
  (built in Slurm job 10601).
- **FFT suite:** `crates/tenferro-one-route-fft/examples/cpu_overhead_gate.rs`
  in `tensor4all/tenferro-rs`; SHA-256
  `a041dc30ead97b079a30eeddd02f15d7e67f9aaae7203caeaa2dccb5b1232813` at both
  revisions.
- **Linalg suite:** `crates/tenferro-one-route-linalg/examples/cpu_overhead_gate.rs`
  in `tensor4all/tenferro-rs`; SHA-256
  `0f1293696296f431e4f09cb3997db7b3236dccbd4e44450c6eefad6764550de2` at AFTER.
  The crate and example are absent at BEFORE (`852e1535`), so the linalg suite
  has no BEFORE rows; it is an AFTER-only absolute overhead gate against the
  bare tlinalg arm in the same binary.
- **Host:** `EVO-X2` (Ryzen AI MAX+ 395), `nproc` 16, measured CPU 0, observer
  CPU 1, governor `performance`, boost `0`, `scaling_max_freq` 3000000
  (3.0 GHz cap), Slurm partition `perf`, `--exclusive`, 16 CPUs, 29000M.
  CPU MHz medians 2974.8–2983.6, minimums 2968.7–2983.1 across the 24 gate
  cells.
- **Slurm jobs:** all COMPLETED, exit 0:0. Build 10601 (Nice 13000,
  TimeLimit 00:30:00, 03:20:06–03:22:57); cells 10602–10607 (Nice 11000,
  TimeLimit 00:10:00, 03:20:02–03:23:19, four FFT rounds in ABBA order and two
  AFTER linalg rounds); ten-launch job 10636 (Nice 11000, TimeLimit 00:10:00,
  04:08:28–04:09:08, 39 s wall).
- **Part 2:** the released route (tenferro 0.19.1 from crates.io, eager
  concrete call on the same input, same baseline build) is measured in a
  separate Slurm job (10647, COMPLETED, exit 0:0, Nice 11500, TimeLimit
  00:15:00); its rows are not in this PR.

## Gate criterion and results

Per-call overhead = median of 30 paired block differences (`ours - bare`)
against the bare arm in the same binary, one process, one thread, release
build, baseline target features, pinned to one allocated CPU. A/A control
requires median absolute paired difference <= `max(5 ns, 10% of bare median)`
or the result is `INVALID`; `INVALID` is never `PASS`.

- FFT `n = 4`: absolute gate limit 60 ns.
- SVD `n = 2`: absolute gate limit 200 ns.
- Cholesky `n = 2`: absolute gate limit 60 ns.
- FFT `n = 64`, `n = 1024` and SVD/Cholesky `n = 8`, `n = 32`: report-only.

Every row in every cell is valid (A/A control within limit).

**FFT `n = 4` (limit 60 ns): BEFORE FAIL, AFTER PASS.** BEFORE 63.30 / 65.38 ns
in rounds 1 / 2; AFTER 51.24 / 51.34 ns.

**SVD `n = 2` (limit 200 ns): AFTER FAIL.** 266.1 / 264.6 ns in rounds 1 / 2.

**Cholesky `n = 2` (limit 60 ns): AFTER FAIL in round 1, PASS in round 2.**
96.3 ns in round 1 (FAIL) and 42.2 ns in round 2 (PASS).

Report-only rows (AFTER rounds 1 / 2 unless noted):

- FFT `n = 64`: BEFORE 56.87 / 55.63 ns, AFTER 42.93 / 42.46 ns.
- FFT `n = 1024`: BEFORE -1.00 / -8.45 ns, AFTER -9.55 / -9.55 ns.
- SVD `n = 8`: 281.7 / 289.3 ns; SVD `n = 32`: 335.0 / 386.5 ns.
- Cholesky `n = 8`: 97.3 / 70.2 ns; Cholesky `n = 32`: -46.1 / -93.2 ns.

The full 24-row harvest is in `rows.tsv` / `rows.csv` and `table.md`; the
round-by-round gate tables are in `table.md`.

## Ten separate launches of the AFTER linalg gate (job 10636)

Job 10636 (`A-p403.3-3500-linalg-10launches`) ran the existing AFTER linalg
binary (`cd3caae0…`, example `0f129369…`) in ten separate processes
`launch-1` … `launch-10` under `results/launches-10636/`. `summary.tsv` and
`launches-diff.tsv` are produced by `launches/summarize.py`; the diff is
`ours - bare` in ns, median over the 30 paired blocks in each launch.

| row | launches | diff median ns | diff range ns | ours median ns | bare median ns |
| --- | ---: | ---: | ---: | ---: | ---: |
| svd n=2 | 10 | 255.9 | 244.3–265.8 | 1560.0 | 1302.9 |
| svd n=8 | 10 | 368.5 | 308.1–508.6 |  |  |
| svd n=32 | 10 | 331.9 | 48.9–555.5 |  |  |
| cholesky n=2 | 10 | 96.5 | 73.9–132.2 | 331.1 | 239.1 |
| cholesky n=8 | 10 | 103.2 | 72.8–179.2 |  |  |
| cholesky n=32 | 10 | -50.1 | -92.0–43.6 |  |  |

The earlier 42.2 ns Cholesky `n = 2` round was a single-round outlier: across
the ten launches the Cholesky `n = 2` diff median is 96.5 ns (range
73.9–132.2 ns), and SVD `n = 2` diff median is 255.9 ns (range 244.3–265.8 ns).

## Files

`rows.tsv` has one row per gate cell × length/operation (24 rows) with the
full recorder columns; `rows.csv` is the same data in CSV and `table.md` is
the harvest table. Raw per-cell records are in `results/` (six gate cells and
`launches-10636/` with `launch-1` … `launch-10`, `summary.tsv` and
`launches-diff.tsv`); job stdout logs are in `logs/` (with the local
work-directory path prefix removed), and the Slurm job table is `jobs.tsv`.
`meta.txt` files keep every recorder field except `binary_path`, which is
omitted; `binary_sha256` is retained. No binaries are included.
