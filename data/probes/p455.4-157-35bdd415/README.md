# p455.4 — threadteam-rs#157 at 35bdd415 evo2 probe

Probe for `tensor4all/threadteam-rs#157` (PR: `feat(team): pin once per Team,
non-blocking pre-wake on team entry (#154)`) on `EVO-X2`.

## Revisions (full 40-hex)

- **Arm A (base, `main`):** threadteam `858b2908b04ce605d54574690e479a5a8747acb0`
  (`tests: skip the hot section shape on oversubscribed hosts (#156)`).
- **Arm B (PR head):** threadteam `35bdd4152968c7a70f5e408b31e03e0ff1bbe8cf`
  (`Say in the Exec::team docs what it does on a Team's token (#154)`).

The probe crate is `tt157-probe` with `colmat =0.37.2`
(`default-features = false`, `features = ["std", "threadteam"]`),
`tenferro-cpu =0.19.1` (`default-features = false`,
`features = ["dtype-c64", "route-report"]`), `tenferro-tensor =0.19.1`, and
`[patch.crates-io] threadteam` pointed at each arm's source tree.

## Target repository choice

The issue/PR text names no benchmark repository or probe format. This job's
checkout is `tensor4all/tenferro-benchmark`, and the owner's cell list includes
tenferro's `dot_general_into`, so this probe lives here. The closest prior
threadteam-rs#154 probe is `data/probes/p431.1-154-30abd4f3` in
`tensor4all/tlinalg-benchmark` (PR #80), whose probe/scripts this directory
reuses (same 20-column TSV row format and ABBA cell structure), extended with
the new `narrow` and `dot` modes.

## Cells

One build job builds both arms. Four cell jobs, one per kind, each ABBA
(A B B A) 3 rounds, class B:

- **qr**: colmat QR 256 (f64) with gaps 0, 1, 5 and 20 ms, at 8 and 16
  threads, 25 launches per arm run (first = index 0, later = index >= 1).
- **gemm**: blocked f64 GEMM (`benches/pin_once.rs` kernel) of 64, 128, 256,
  512, 1024 and 2048 at 2, 4 and 8 threads, gap 0 (launches 201/201/61/61/21/9).
- **narrow**: narrow team scopes (width 2, 4, 8) opened often on a wider Team
  (width 16), fresh narrow token per call, empty section, ns/call.
- **dot**: tenferro 0.19.1 `dot_general_read_into` (the engine call behind
  `dot_general_into`) `(400x12)(12x4)` `c64` at 1, 2 and 4 threads, ns/call.

## Host and method

- Host: `EVO-X2` (`AMD Ryzen AI MAX+ 395`), 16 CPUs, SMT off, boost 0,
  governor `performance`, max frequency 3.0 GHz; Slurm partition `perf`,
  `--exclusive`, `-N 1 -n 1 -c 16`, `--mem=29000M`.
- Class B: build job 30 min (`nice=23000`), cell jobs 15 min (`nice=21500`);
  build gates all cells with `afterok`; cell-to-cell `afterany`.
- Quiet-host idle gate before every ABBA round (worst CPU busy <= 0.05 over
  3 s); `power.py` records governor/boost before and after each job; fsync
  after every cell write.
- Scripts start with `cd "$SLURM_SUBMIT_DIR"`; submit from the work folder
  `~/work/p455.4-157-35bdd415` on evo2.

## Rehearsal on evo (shared host, not authoritative)

Ran before submission on `shinaoka-EVO-X1Pro` (slot affinity CPUs 4-11,
`nproc` 8, boost on) with `TT157_REHEARSE=1`: one reduced run of each cell
kind (`qr`, `gemm`, `narrow`, `dot`) ran to its record file
`rehearsal/cells/{qr,gemm,narrow,dot}.tsv` (264 rows total: qr 96, gemm 144,
narrow 12, dot 12), and `scripts/harvest.py` produced 40 summary rows and 40
round rows. Rehearsal numbers are not results.

## Jobs

Submitted 2027-01-02T11:59:48 JST from `~/work/p455.4-157-35bdd415` on evo2.
Class B: build `nice=23000` (30 min), cells `nice=21500` (15 min).
The queue showed `A-p281.6-small-openblas-8t` (job 10952) running on `EVO-X2`;
`scontrol show job 11143` predicted the build start at 12:53:00 JST, but the
build actually started at 12:11:08 JST once that job finished. The whole chain
finished at 12:24:01 JST on 2027-01-02; all five jobs `COMPLETED` with exit
code 0:0.

| job id | name | dependency | time limit | nice | state | runtime | start–end (JST) |
|---:|---|---|---|---:|---|---:|---|
| 11143 | `B-p455.4-build` | - | 00:30:00 | 23000 | COMPLETED | 00:02:43 | 12:11:08–12:13:51 |
| 11144 | `B-p455.4-qr` | `afterok:11143` | 00:15:00 | 21500 | COMPLETED | 00:01:39 | 12:13:52–12:15:31 |
| 11145 | `B-p455.4-gemm` | `afterok:11143,afterany:11144` | 00:15:00 | 21500 | COMPLETED | 00:07:23 | 12:15:31–12:22:54 |
| 11146 | `B-p455.4-narrow` | `afterok:11143,afterany:11145` | 00:15:00 | 21500 | COMPLETED | 00:00:32 | 12:22:55–12:23:27 |
| 11147 | `B-p455.4-dot` | `afterok:11143,afterany:11146` | 00:15:00 | 21500 | COMPLETED | 00:00:34 | 12:23:27–12:24:01 |

Work folder on evo2: `~/work/p455.4-157-35bdd415`.

## Harvest

Run on evo2 from `~/work/p455.4-157-35bdd415` after the chain finished:

```sh
python3 scripts/harvest.py
```

Wrote 22728 rows into `rows.tsv`, 40 summary rows into `summary.tsv` /
`summary.md`, and 120 round rows into `rounds.tsv`. All rows report
`host=EVO-X2`, `nproc=16`; the per-row `mhz` column (see `summary.tsv`) ranges
from 2925.5 to 2988.6 MHz (median 2964.0, p5 2923.4, p95 2977.7 over all
22728 rows). Power profile before and after every job: boost=0, governor
`performance`, max 3.0 GHz, online CPUs 0-15 (fixed throughout).

## Results

Arms: A = base `858b2908b04ce605d54574690e479a5a8747acb0`,
B = PR head `35bdd4152968c7a70f5e408b31e03e0ff1bbe8cf`. Values are medians
over the three ABBA rounds (A B B A per round); B/A < 1 means B is faster.

| cell | row | T | variant | phase | unit | A med | B med | B/A | rounds B/A | MHz |
|---|---|---:|---|---|---|---:|---:|---:|---|---:|
| qr | qr | 8 | n256_gap0 | first | us | 690.333 | 681.559 | 0.9873 | r1:1.0035,r2:0.9895,r3:0.9746 | 2955.9 |
| qr | qr | 8 | n256_gap0 | later | us | 640.880 | 636.455 | 0.9931 | r1:0.9937,r2:0.9923,r3:0.9960 | 2962.8 |
| qr | qr | 8 | n256_gap1 | first | us | 711.963 | 714.803 | 1.0040 | r1:1.0021,r2:0.9999,r3:1.0803 | 2963.1 |
| qr | qr | 8 | n256_gap1 | later | us | 693.963 | 685.823 | 0.9883 | r1:0.9879,r2:0.9924,r3:0.9843 | 2960.3 |
| qr | qr | 8 | n256_gap5 | first | us | 715.823 | 710.188 | 0.9921 | r1:0.9769,r2:0.9937,r3:0.9987 | 2949.1 |
| qr | qr | 8 | n256_gap5 | later | us | 696.034 | 691.458 | 0.9934 | r1:0.9904,r2:0.9922,r3:0.9964 | 2950.4 |
| qr | qr | 8 | n256_gap20 | first | us | 756.441 | 1040.043 | 1.3749 | r1:0.9587,r2:1.3819,r3:0.9545 | 2961.2 |
| qr | qr | 8 | n256_gap20 | later | us | 1571.806 | 1494.863 | 0.9510 | r1:0.9516,r2:0.9517,r3:0.9498 | 2960.4 |
| qr | qr | 16 | n256_gap0 | first | us | 767.531 | 753.771 | 0.9821 | r1:0.9774,r2:0.9809,r3:0.9711 | 2959.5 |
| qr | qr | 16 | n256_gap0 | later | us | 721.838 | 711.528 | 0.9857 | r1:0.9821,r2:0.9882,r3:0.9868 | 2963.0 |
| qr | qr | 16 | n256_gap1 | first | us | 786.900 | 755.967 | 0.9607 | r1:0.9411,r2:0.9729,r3:1.0000 | 2951.5 |
| qr | qr | 16 | n256_gap1 | later | us | 731.048 | 715.412 | 0.9786 | r1:0.9162,r2:0.9838,r3:1.0475 | 2957.7 |
| qr | qr | 16 | n256_gap5 | first | us | 792.560 | 784.370 | 0.9897 | r1:0.9917,r2:1.0887,r3:0.9646 | 2952.4 |
| qr | qr | 16 | n256_gap5 | later | us | 776.986 | 763.911 | 0.9832 | r1:0.9931,r2:1.0191,r3:0.9736 | 2957.4 |
| qr | qr | 16 | n256_gap20 | first | us | 1207.812 | 1159.394 | 0.9599 | r1:1.1499,r2:9.8670,r3:0.8363 | 2965.9 |
| qr | qr | 16 | n256_gap20 | later | us | 2232.440 | 1792.589 | 0.8030 | r1:0.8094,r2:0.5010,r3:0.8032 | 2964.9 |
| gemm | gemm | 2 | n64_gap0 | - | us | 32.009 | 29.299 | 0.9153 | r1:0.9165,r2:0.9159,r3:0.9148 | 2971.7 |
| gemm | gemm | 2 | n128_gap0 | - | us | 233.563 | 231.652 | 0.9918 | r1:0.9921,r2:0.9925,r3:0.9910 | 2963.9 |
| gemm | gemm | 2 | n256_gap0 | - | us | 1847.337 | 1849.637 | 1.0012 | r1:1.0013,r2:1.0014,r3:1.0011 | 2965.1 |
| gemm | gemm | 2 | n512_gap0 | - | us | 14860.316 | 14900.761 | 1.0027 | r1:1.0028,r2:1.0013,r3:1.0029 | 2964.5 |
| gemm | gemm | 2 | n1024_gap0 | - | us | 120434.631 | 120853.068 | 1.0035 | r1:1.0034,r2:1.0036,r3:1.0031 | 2966.6 |
| gemm | gemm | 2 | n2048_gap0 | - | us | 1010365.972 | 1012514.289 | 1.0021 | r1:0.9991,r2:1.0024,r3:0.9886 | 2968.8 |
| gemm | gemm | 4 | n64_gap0 | - | us | 17.999 | 15.380 | 0.8545 | r1:0.8549,r2:0.8538,r3:0.8549 | 2955.6 |
| gemm | gemm | 4 | n128_gap0 | - | us | 119.226 | 116.702 | 0.9788 | r1:0.9804,r2:0.9783,r3:0.9781 | 2962.7 |
| gemm | gemm | 4 | n256_gap0 | - | us | 925.555 | 925.600 | 1.0000 | r1:1.0001,r2:0.9998,r3:1.0005 | 2968.1 |
| gemm | gemm | 4 | n512_gap0 | - | us | 7403.361 | 7422.195 | 1.0025 | r1:1.0027,r2:1.0018,r3:1.0032 | 2970.3 |
| gemm | gemm | 4 | n1024_gap0 | - | us | 59981.695 | 60162.735 | 1.0030 | r1:1.0028,r2:1.0020,r3:1.0029 | 2969.8 |
| gemm | gemm | 4 | n2048_gap0 | - | us | 503391.965 | 503316.622 | 0.9999 | r1:1.0033,r2:0.9949,r3:0.9985 | 2974.7 |
| gemm | gemm | 8 | n64_gap0 | - | us | 11.600 | 8.950 | 0.7716 | r1:0.7760,r2:0.7708,r3:0.7684 | 2925.5 |
| gemm | gemm | 8 | n128_gap0 | - | us | 62.348 | 59.448 | 0.9535 | r1:0.9554,r2:0.9535,r3:0.9525 | 2959.3 |
| gemm | gemm | 8 | n256_gap0 | - | us | 467.841 | 465.890 | 0.9958 | r1:0.9961,r2:0.9961,r3:0.9955 | 2966.4 |
| gemm | gemm | 8 | n512_gap0 | - | us | 3699.518 | 3714.667 | 1.0041 | r1:1.0036,r2:1.0045,r3:1.0039 | 2968.1 |
| gemm | gemm | 8 | n1024_gap0 | - | us | 29865.459 | 29997.804 | 1.0044 | r1:1.0042,r2:1.0046,r3:1.0029 | 2966.6 |
| gemm | gemm | 8 | n2048_gap0 | - | us | 249901.264 | 249862.020 | 0.9998 | r1:0.9997,r2:0.9987,r3:0.9999 | 2988.6 |
| narrow | narrow | 16 | wide16_narrow2 | - | ns | 3082.602 | 606.330 | 0.1967 | r1:0.1933,r2:0.1935,r3:0.1967 | 2980.1 |
| narrow | narrow | 16 | wide16_narrow4 | - | ns | 3165.650 | 667.430 | 0.2108 | r1:0.2088,r2:0.2122,r3:0.2174 | 2973.4 |
| narrow | narrow | 16 | wide16_narrow8 | - | ns | 3443.865 | 946.745 | 0.2749 | r1:0.2765,r2:0.2698,r3:0.2759 | 2966.8 |
| dot | dot_general_into | 1 | c64_400x12x4 | - | ns | 2242.880 | 2224.255 | 0.9917 | r1:0.9890,r2:0.9940,r3:0.9875 | 2984.8 |
| dot | dot_general_into | 2 | c64_400x12x4 | - | ns | 4914.870 | 2309.350 | 0.4699 | r1:0.4724,r2:0.4673,r3:0.4681 | 2970.7 |
| dot | dot_general_into | 4 | c64_400x12x4 | - | ns | 4751.225 | 2136.480 | 0.4497 | r1:0.4435,r2:0.4495,r3:0.4652 | 2965.2 |

Before → after (B/A medians):

- **narrow** (16-wide team, narrow width 2/4/8): 3082.6 → 606.3 ns
  (0.197x), 3165.7 → 667.4 ns (0.211x), 3443.9 → 946.7 ns (0.275x) —
  the pin-once change cuts narrow-team entry cost 3.6–5.1x.
- **dot** (tenferro `dot_general_read_into` (400x12)(12x4) c64): 1T
  2242.9 → 2224.3 ns (0.992x, parity); 2T 4914.9 → 2309.4 ns (0.470x);
  4T 4751.2 → 2136.5 ns (0.450x) — multi-thread dot is ~2.1–2.2x faster.
- **gemm** (f64 64–2048 at 2/4/8T): small n improved (n64: 2T 32.01 → 29.30
  us 0.915x, 4T 18.00 → 15.38 us 0.855x, 8T 11.60 → 8.95 us 0.772x; n128
  0.95–0.99x); n>=256 within ±0.5% of parity (noise-level, some 1.002–1.004x).
- **qr** (colmat QR 256 f64, gaps 0/1/5/20 ms, 8/16T): gaps 0/1/5 ms are
  within ~1–4% of parity (first-launch gap1 16T 0.961x, later 0.979–0.994x);
  gap 20 ms shows the largest spread, with noisy first-launch rows and later
  rows 1571.8 → 1494.9 us (8T, 0.951x) and 2232.4 → 1792.6 us (16T, 0.803x,
  round 2 has an outlier 0.501x).

## Files

- `rows.tsv` — 22728 harvested raw/summary rows (20-column probe format).
- `summary.tsv`, `summary.md` — 40 per-cell summary rows (medians, p5/p95,
  B/A, per-round B/A, host, MHz, nproc, binary sha256).
- `rounds.tsv` — 120 per-round A/B medians.
- `logs/` — sanitized Slurm stdout/stderr (`11143`–`11147`), cell logs,
  idle-gate logs, power checks and submit logs.

## Not covered

- No released-crate `threadteam 0.7.6` arm: both arms were built from source
  trees (`src/threadteam-base` at `858b2908`, `src/threadteam-head` at
  `35bdd415`), both reporting version 0.7.6.
- No foreign-load arm: all runs were on an exclusive, idle host (`--exclusive`,
  idle gate worst CPU busy <= 0.05 before every ABBA round).
