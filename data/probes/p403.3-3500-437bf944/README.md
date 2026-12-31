# p403.3 — evo2 FFT and linalg overhead gates for tenferro-rs#3500 at 437bf944

Quiet-host evo2 measurement of the one-route FFT and linalg CPU-overhead gates
for `tensor4all/tenferro-rs#3500` at `437bf944`, followed by ten separate
process launches of the AFTER linalg gate and a separate released-route
comparison (`tenferro 0.19.1` from crates.io, ten separate launches).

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
  TimeLimit 00:30:00, 03:20:06–03:22:57 JST); cells 10602–10607 (Nice 11000,
  TimeLimit 00:10:00, 03:20:02–03:23:19 JST, two rounds r1/r2 × two sides
  before/after in ABBA order for FFT and two AFTER linalg rounds); ten-launch
  job 10636 (Nice 11000, TimeLimit 00:10:00, 04:08:28–04:09:08 JST, 39 s
  wall); released-route job 10647 (Nice 11500, TimeLimit 00:15:00,
  04:38:23–04:41:30 JST, RunTime 00:03:07). Wall-clock times in this README are
  JST; `meta.txt` timestamps are UTC.
- **Part 2:** the released comparison is a job of its own: Slurm job 10647
  (`A-p403.3-3500-linalg-released`), separate from the gate chain and the
  ten-launch job, with ten separate process launches of the released route.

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
`launches-diff.tsv` are produced by `scripts/summarize.py`; the diff is
`ours - bare` in ns, median over the 30 paired blocks in each launch.

| row | launches | diff median ns | diff range ns | ours median ns | bare median ns |
| --- | ---: | ---: | ---: | ---: | ---: |
| svd n=2 | 10 | 255.9 | 244.3–265.8 | 1560.0 | 1302.9 |
| svd n=8 | 10 | 368.5 | 308.1–508.6 | 6314.6 | 5928.2 |
| svd n=32 | 10 | 331.9 | 48.9–555.5 | 50194.4 | 49860.1 |
| cholesky n=2 | 10 | 96.5 | 73.9–132.2 | 331.1 | 239.1 |
| cholesky n=8 | 10 | 103.2 | 72.8–179.2 | 518.5 | 419.3 |
| cholesky n=32 | 10 | -50.1 | -92.0–43.6 | 2146.8 | 2194.6 |

The earlier 42.2 ns Cholesky `n = 2` round was a single-round outlier: across
the ten launches the Cholesky `n = 2` diff median is 96.5 ns (range
73.9–132.2 ns), and SVD `n = 2` diff median is 255.9 ns (range 244.3–265.8 ns).

## Released route (tenferro 0.19.1 from crates.io, job 10647)

The released comparison is a job of its own (Slurm 10647, COMPLETED, exit 0:0,
Nice 11500, TimeLimit 00:15:00, 04:38:23–04:41:30 JST, RunTime 00:03:07, partition
`perf`, `--exclusive`, 16 CPUs, 29000M, measured CPU 0, observer CPU 1). It
measures `tenferro-linalg`, `tenferro-cpu` and `tenferro-tensor` at `0.19.1`
from crates.io, using the released eager concrete call (`Tensor::svd` /
`Tensor::cholesky`) alternating against the same bare `tlinalg` call on the
same input matrix as the one-route linalg gate. Same baseline build: release
profile, baseline target features, one process and one thread per launch, 30
blocks with alternating order, median of the 30 paired differences, bare-vs-bare
A/A control, allocations counted. The harness is `scripts/released/`
(`Cargo.toml` SHA-256
`3179a58fbeb13d36f6e4603989008064cfa28f4fe0d099d81c53c01d89e1d9d7`, `Cargo.lock`
SHA-256 `ca22814129e1b6de40c866effd785f71fd6358b0a9cd26554c025a92b4a596fd`,
`src/main.rs` SHA-256
`7d1c66842bc2a7328562ff12c8083ff389bbe6178246b2158d07ed86c4a0b280`);
the built binary SHA-256 is
`2d5a18ca33c6675f201e38676f8f1c1cc623470c571b056e18a341e03639ffcd` (not
included). Patches in `[patch.crates-io]`: `tlinalg` rev
`3c516caaf7571c7a2601cc0a971958ff5e216ce2` and `strided-view`,
`strided-perm`, `strided-basic`, `strided-nn`, `strided-fused`,
`strided-kernel` rev `05e1942ea5cf83d552a81499f5bfec75841e7a39` from git.
Cargo.lock registry checksums: `tenferro-linalg` 0.19.1
`86eb579fe9e901fa305efb0cbb3324ad175b6b8f14919952fbc43e34b91290c2`,
`tenferro-cpu` 0.19.1
`930148fb7acb5020905b3ac73d2a31ce9795db7575fa9a17de60175695cc585c`,
`tenferro-tensor` 0.19.1
`bca337e66546d01ad935cb1af58081769101736e8a4f7f5f6bbc311844e41203`.
Ten separate launches `launch-1` … `launch-10` under `results/released-10647/`;
`summary.tsv` and `launches-diff.tsv` are produced by
`scripts/summarize.py`. Time above the same bare call (`ours - bare`, ns,
median and range over the 10 launches):

| row | launches | diff median ns | diff range ns | ours median ns (range) | bare median ns (range) |
| --- | ---: | ---: | ---: | ---: | ---: |
| svd n=2 | 10 | 1347.9 | 1335.5–1397.2 | 2623.1 (2598.0–2664.0) | 1265.7 (1257.4–1292.5) |
| svd n=8 | 10 | 1423.3 | 1366.5–1526.0 | 7316.6 (7277.2–7368.4) | 5882.5 (5811.3–5920.0) |
| svd n=32 | 10 | 3269.2 | 2757.3–3491.7 | 54301.8 (54068.8–54571.2) | 51087.9 (50766.4–51444.2) |
| cholesky n=2 | 10 | 671.7 | 651.6–704.9 | 905.0 (896.5–950.3) | 234.8 (232.0–245.8) |
| cholesky n=8 | 10 | 665.1 | 636.8–700.3 | 1091.7 (1076.9–1131.6) | 429.2 (416.6–439.9) |
| cholesky n=32 | 10 | 515.8 | 483.4–554.0 | 2585.8 (2558.0–2625.9) | 2069.7 (2046.0–2103.6) |

Every released-route row is valid (A/A control within limit); no gate limit is
applied on this route (all rows `REPORT`). CPU MHz medians across the 60
released rows are 2972.6–2981.5 with minimums 2969.3–2973.4. The released eager
route's time above bare is larger than the AFTER one-route medians above
(e.g. SVD `n = 2` 1347.9 ns vs 255.9 ns; Cholesky `n = 2` 671.7 ns vs 96.5 ns).

## Files

`rows.tsv` has one row per gate cell × length/operation (24 rows) with the
full recorder columns; `rows.csv` is the same data in CSV and `table.md` is
the harvest table (with the released-route summary appended). Raw per-cell
records are in `results/` (six gate cells, `launches-10636/` with `launch-1` …
`launch-10`, and `released-10647/` with `launch-1` … `launch-10`, each with
`summary.tsv` and `launches-diff.tsv`); job stdout logs are in `logs/` (with
the local work-directory path prefix removed), and the Slurm job table is
`jobs.tsv`. Scripts are in `scripts/` (`job.sbatch`, `cells.tsv` read by
`job.sbatch`, `run_cell.py`, `harvest.py`, `launch.sbatch` with the `REHEARSE`
switch, `released.sbatch`, `summarize.py`, and the released harness under
`scripts/released/`); the
scripts have the local home-directory prefix replaced by `$HOME`. `meta.txt`
files keep every recorder field except `binary_path`, which is omitted;
`binary_sha256` is retained. No binaries are included.
