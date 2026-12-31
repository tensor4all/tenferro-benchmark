# p403.4 — evo2 FFT gate and linalg ten-launch arms for tenferro-rs#3500 at 1b426e72

Quiet-host evo2 measurement of the one-route FFT CPU-overhead gate for
`tensor4all/tenferro-rs#3500` at `1b426e72`, followed by ten separate process
launches per arm of the linalg gate (BEFORE and AFTER alternating).

- **BEFORE (40-hex):** `437bf9445ff8e20e4b43e5472e6d149142c85a69` —
  `redesign/one-route` previous PR #3500 head, revision role
  `pr_previous_head`. Its binaries were reused from the previous measurement
  (not rebuilt): FFT binary SHA-256
  `6c1073769c3e0643a303ca35fcedaeb17ee0686f57ad02ce3febf56f2733fd2f`,
  linalg binary SHA-256
  `cd3caae03bf104045cc576e4c3dbc2041ad9bf5c1a149ef7cee8905bdfa64e41`.
- **AFTER (40-hex):** `1b426e72cb051c60ce54fc140260c2ec1cdd2e23` —
  `redesign/one-route` PR #3500 head (`one-route/s2-t9-linalg`), revision role
  `pr_head`; FFT binary SHA-256
  `6c1073769c3e0643a303ca35fcedaeb17ee0686f57ad02ce3febf56f2733fd2f`,
  linalg binary SHA-256
  `0c771a488f23a6a21292a3b6ec4aaf63bcaf39e860ef204e6065baad1f56ce07`
  (built in Slurm job 10655).
- **FFT suite:** `crates/tenferro-one-route-fft/examples/cpu_overhead_gate.rs`
  in `tensor4all/tenferro-rs`; SHA-256
  `a041dc30ead97b079a30eeddd02f15d7e67f9aaae7203caeaa2dccb5b1232813` at both
  revisions.
- **Linalg suite:** `crates/tenferro-one-route-linalg/examples/cpu_overhead_gate.rs`
  in `tensor4all/tenferro-rs`; SHA-256
  `0f1293696296f431e4f09cb3997db7b3236dccbd4e44450c6eefad6764550de2` at both
  revisions.
- **Cargo patches:** `tlinalg` rev
  `3c516caaf7571c7a2601cc0a971958ff5e216ce2` and `strided-*` rev
  `05e1942ea5cf83d552a81499f5bfec75841e7a39` (from the AFTER build log).
- **Host:** `EVO-X2` (Ryzen AI MAX+ 395), `nproc` 16, measured CPU 0, observer
  CPU 1, governor `performance`, boost `0`, `scaling_max_freq` 3000000
  (3.0 GHz cap), Slurm partition `perf`, `--exclusive`, 16 CPUs, 29000M.
  CPU MHz medians 2971.4–2977.4, minimums 2967.1–2976.9 across the 12 gate
  rows; across the 120 launch rows medians 2970.4–2976.0, minimums
  2964.8–2970.8.
- **Slurm jobs:** all COMPLETED, exit 0:0, confirmed in `jobcomp.log` and
  `events.log`. Build 10655 (`A-p403.4-3500-build-after`, Nice 13000,
  TimeLimit 00:30:00, 05:51:22–05:54:13 JST, RunTime 00:02:51); FFT cells
  10656–10659 (`A-p403.4-3500-{before,after}-fft-r{1,2}`, Nice 11000,
  TimeLimit 00:10:00, 05:54:13–05:54:29 JST, four 4 s runs) in ABBA order
  before-r1, after-r1, after-r2, before-r2; ten-launch linalg job 10660
  (`A-p403.4-3500-linalg-10launches`, Nice 11500, TimeLimit 00:15:00,
  05:54:32–05:55:51 JST, RunTime 00:01:19). Wall-clock times in this README
  are JST; `meta.txt` timestamps are UTC.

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

**FFT `n = 4` (limit 60 ns): BEFORE PASS, AFTER PASS.** BEFORE 51.36 / 50.42 ns
in rounds 1 / 2; AFTER 57.02 / 58.02 ns. AFTER is 5.7–7.6 ns higher than BEFORE
in both rounds but remains under the 60 ns limit.

Report-only FFT rows (BEFORE rounds 1 / 2, AFTER rounds 1 / 2):

- FFT `n = 64`: BEFORE 44.17 / 46.97 ns, AFTER 45.66 / 51.06 ns.
- FFT `n = 1024`: BEFORE 7.55 / 21.05 ns, AFTER 15.00 / -3.50 ns.

The full 12-row FFT harvest is in `rows.tsv` / `rows.csv` and `table.md`; the
round-by-round gate table and BEFORE/AFTER ratio are in `table.md`.

## Ten separate launches per linalg arm (job 10660)

Job 10660 (`A-p403.4-3500-linalg-10launches`) ran the BEFORE linalg binary
(`cd3caae0…`) and the AFTER linalg binary (`0c771a48…`) in ten separate
processes each, alternating BEFORE and AFTER, under
`results/launches-10660/{before,after}/launch-1` … `launch-10`. `summary.tsv`,
`launches-diff.tsv` and `summary-arms.tsv` are produced by
`scripts/summarize.py` and `scripts/summarize_arms.py`; the diff is
`ours - bare` in ns, median over the 30 paired blocks in each launch, with
median and range over the ten launches. All 120 launch rows are valid
(A/A control within limit).

| row | arm | launches | diff median ns | diff range ns | ours median ns | bare median ns |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| svd n=2 | before | 10 | 245.8 | [240.0, 284.7] | 1547.1 | 1302.5 |
| svd n=2 | after | 10 | 231.6 | [224.1, 250.2] | 1536.4 | 1304.2 |
| svd n=8 | before | 10 | 260.1 | [230.2, 320.9] | 6169.6 | 5878.6 |
| svd n=8 | after | 10 | 235.2 | [122.8, 281.4] | 6157.8 | 5972.3 |
| svd n=32 | before | 10 | 236.1 | [-138.0, 734.2] | 50224.4 | 50003.2 |
| svd n=32 | after | 10 | 216.2 | [-45.5, 426.0] | 49857.2 | 49678.2 |
| cholesky n=2 | before | 10 | 66.9 | [40.5, 125.5] | 320.8 | 245.6 |
| cholesky n=2 | after | 10 | 51.2 | [41.4, 70.7] | 299.6 | 244.7 |
| cholesky n=8 | before | 10 | 90.4 | [46.6, 137.6] | 519.0 | 423.0 |
| cholesky n=8 | after | 10 | 60.8 | [39.0, 78.4] | 479.3 | 415.9 |
| cholesky n=32 | before | 10 | -57.8 | [-193.0, -26.7] | 2139.7 | 2203.4 |
| cholesky n=32 | after | 10 | -95.7 | [-115.3, -50.4] | 1990.2 | 2077.6 |

Against the linalg gate limits, SVD `n = 2` (limit 200 ns) is over limit in
10/10 launches for both arms (median 245.8 ns BEFORE, 231.6 ns AFTER).
Cholesky `n = 2` (limit 60 ns) passes in 5/10 launches BEFORE (median 66.9 ns)
and 6/10 launches AFTER (median 51.2 ns). The other rows are report-only. The
AFTER diff medians are lower than BEFORE for every one of the six rows.

## Files

`rows.tsv` has one row per FFT gate cell × length (12 rows) with the full
recorder columns; `rows.csv` is the same data in CSV and `table.md` is the
harvest table with the ten-launch linalg arm summary appended. Raw per-cell
records are in `results/` (four FFT cells and `launches-10660/` with
`before/` and `after/`, each `launch-1` … `launch-10`, plus `summary.tsv`,
`launches-diff.tsv` and `summary-arms.tsv`); job stdout logs are in `logs/`
(with the local work-directory path prefix removed), and the Slurm job table
is `jobs.tsv`. Scripts are in `scripts/` (`job.sbatch`, `cells.tsv` read by
`job.sbatch`, `run_cell.py`, `launch.sbatch`, `summarize.py`,
`summarize_arms.py`, `harvest.py`); the scripts have the local home-directory
prefix replaced by `$HOME`. `meta.txt` files keep every recorder field except
`binary_path`, which is omitted; `binary_sha256` is retained. No binaries are
included.
