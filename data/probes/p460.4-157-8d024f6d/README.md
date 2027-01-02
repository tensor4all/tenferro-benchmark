# p460.4 — threadteam-rs#157 at 8d024f6d evo2 probe

Probe for `tensor4all/threadteam-rs#157` (PR: `feat(team): pin once per Team,
non-blocking pre-wake on team entry (#154)`) on `EVO-X2`, five ABBA rounds,
including the first-call-after-20-ms `qrfirst` cell and the 20/200 ms wake-up
(`open`) cell at 8 and 16 threads.

## Revisions (full 40-hex)

- **Arm A (base, `main`):** threadteam `858b2908b04ce605d54574690e479a5a8747acb0`
  (`tests: skip the hot section shape on oversubscribed hosts (#156)`).
- **Arm B (PR head):** threadteam `8d024f6d0dcc37578576dae62a1daa25c843b5ba`
  (`pin once per Team, non-blocking pre-wake on team entry`).

The probe crate is `tt157-probe` with `colmat =0.37.2`
(`default-features = false`, `features = ["std", "threadteam"]`),
`tenferro-cpu =0.19.1` (`default-features = false`,
`features = ["dtype-c64", "route-report"]`), `tenferro-tensor =0.19.1`, and
`[patch.crates-io] threadteam` pointed at each arm's source tree.

## Harness and provenance SHAs

- **Harness source:** `probe/src/main.rs` SHA-256
  `94c49e7dc403a7f2858a0a5b1f6be0221f81dc593a4332a4460fbd450e11ef88`;
  `probe/Cargo.toml.template` SHA-256
  `50bac66f8edcf109df5289c28e3a09b696dd260d251e0cdf918a335f63ece322`.
  Scripts: `scripts/build.sbatch` `d5802b889f1a7ad5525da17a95a1ea9b57f1ad9be1cdbc532d9a4216a5b4b78a`,
  `scripts/cell.sbatch` `b83538c10af13a77442a1ebf456535b912830662c7ee1ff56c59397444832255`,
  `scripts/harvest.py` `e18671a5d8c944dab89aab655591b92da5f6b708dc71e837c2c0e6afe4cb06a0`,
  `scripts/submit.py` `a2c9b8f55f01c953717e151d8832eb15e1523021314f6ad78df53e9ba8ff8b9e`.
- **Built binaries (SHA-256, job `11239`; `build/binaries.tsv`, per-row `bin_sha`):**
  - arm A (`858b2908`): `d85cef154f29bd161b96e9084a2f5cd52abeec8a80e786fc6e746a751d8ee69a`
  - arm B (`8d024f6d`): `4915a1037ed84ebb59cb55bfb1205d97c40485fa3594dd43b80ee155a9c09d5e`
- **Toolkit:** this probe is standalone (`scripts/` copied from the earlier
  threadteam-rs#157 evo2 probe `p455.4`); no `campaign-toolkit` code is invoked.
  The repository's `campaign-toolkit` pin at the base commit is
  `5b71c13c85fd4ae8bb86eef26fb8a892f1125787` (unchanged by this PR).
- **Toolchain (job `11239`):** `rustc 1.100.0 (0ef1bc386 2026-11-09)`,
  `cargo 1.100.0 (3acc79c0c 2026-11-05)`.

## Target repository choice

The issue/PR text names no benchmark repository or probe format. This job's
checkout is `tensor4all/tenferro-benchmark`, and the owner's cell list includes
tenferro's `dot_general_into`, so this probe lives here. The layout and scripts
reuse the earlier threadteam-rs#157 evo2 probe
`data/probes/p455.4-157-35bdd415`, extended with the `qrfirst` first-call cell
and the `wakeup` (`open`) cell at 8/16 threads with 5 rounds.

## Cells

One build job builds both arms. Six cell jobs, each ABBA (A B B A) 5 rounds,
class A:

- **qr**: colmat QR 256 (f64) with gaps 0, 1, 5 and 20 ms, at 8 and 16
  threads, 50 launches per arm run (first = index 0, later = index >= 1), plus
  **qr_first** (first call after a 20 ms gap) at 8 threads, 50 trials per arm
  run pooled per arm.
- **gemm**: blocked f64 GEMM (`benches/pin_once.rs` kernel) of 64, 128, 256,
  512, 1024 and 2048 at 2, 4 and 8 threads, gap 0 (launches 201/201/61/61/21/9).
- **narrow**: narrow team scopes (width 2, 4, 8) opened often on a wider Team
  (width 16), fresh narrow token per call, empty section, ns/call.
- **dot**: tenferro 0.19.1 `dot_general_read_into` (the engine call behind
  `dot_general_into`) `(400x12)(12x4)` `c64` at 1, 2 and 4 threads, ns/call.
- **wakeup**: team `open` after a 20 ms or 200 ms gap, at 8 threads (job
  `11244`) and 16 threads (job `11245`), 401 samples + 20 warmups per arm run,
  us/call. **The 8-thread wake-up rows are missing from the harvest:** both
  jobs write `cells/wakeup.tsv` (`OUT="cells/$CELL.tsv"` in `scripts/cell.sbatch`),
  so job `11245` truncated and replaced job `11244`'s file. Job `11244` ran to
  completion (`COMPLETED 0:0`, cell log and all 10 t8 idle-gate logs present),
  but its raw and summary rows were not retained anywhere (stdout is redirected
  to the cell file, not to `logs/`). Only the 16-thread wake-up rows are in
  `rows.tsv`/`summary.*`. The owner read the 8-thread wake-up rows before they
  were lost: 264 → 173 us (B/A ≈ 0.655), 10 runs each side, for both the 20 ms
  and 200 ms wake-up gaps. These numbers are the owner's reading and are not in
  the committed rows. There is no rerun (owner 2026-01-02 22:15). The template
  is changed so one file per job (separate change, not in this PR).

## Host and method

- Host: `EVO-X2` (`AMD Ryzen AI MAX+ 395`), 16 CPUs, SMT off, boost 0,
  governor `performance`, max frequency 3.0 GHz; Slurm partition `perf`,
  `--exclusive`, `-N 1 -n 1 -c 16`, `--mem=29000M`.
- Class A: nice = `10000 + 100 * minutes` (build 11500, qr 12000, gemm 13000,
  narrow/dot 11500, wakeup 14200). Build gates all cells with `afterok`;
  cell-to-cell `afterany`.
- Quiet-host idle gate before every ABBA round (worst CPU busy <= 0.05 over
  3 s, up to 3 attempts). One gate (`gemm-t8-n1024-r2`) failed attempts 1 and 2
  (`worst=0.077`, `0.060`) and passed attempt 3. `power.py` records
  governor/boost before and after every job; fsync after every cell write.
- Scripts start with `cd "$SLURM_SUBMIT_DIR"`; submitted from the work folder
  `~/work/p460.4-157-8d024f6d` on evo2.

## Jobs

Submitted 2027-01-02T19:58:18 JST from `~/work/p460.4-157-8d024f6d` on evo2.
All seven jobs `COMPLETED` with exit code `0:0` (no failed cell). Times are JST
from `scontrol show job`.

| job id | name | dependency | time limit | nice | state | exit | runtime | start–end (JST) |
|---:|---|---|---|---:|---|---|---|---:|---|
| 11239 | `A-p460.4-tt157-build` | - | 00:15:00 | 11500 | COMPLETED | `0:0` | 00:02:42 | 19:59:12–20:01:54 |
| 11240 | `A-p460.4-tt157-qr` | `afterok:11239` | 00:20:00 | 12000 | COMPLETED | `0:0` | 00:03:52 | 20:02:17–20:06:09 |
| 11241 | `A-p460.4-tt157-gemm` | `afterok:11239,afterany:11240` | 00:30:00 | 13000 | COMPLETED | `0:0` | 00:12:21 | 20:07:29–20:19:50 |
| 11242 | `A-p460.4-tt157-narrow` | `afterok:11239,afterany:11241` | 00:15:00 | 11500 | COMPLETED | `0:0` | 00:00:54 | 20:19:50–20:20:44 |
| 11243 | `A-p460.4-tt157-dot` | `afterok:11239,afterany:11242` | 00:15:00 | 11500 | COMPLETED | `0:0` | 00:00:57 | 20:20:44–20:21:41 |
| 11244 | `A-p460.4-tt157-wakeup-t8` | `afterok:11239,afterany:11243` | 00:42:00 | 14200 | COMPLETED | `0:0` | 00:31:40 | 20:21:44–20:53:24 |
| 11245 | `A-p460.4-tt157-wakeup-t16` | `afterok:11239,afterany:11244` | 00:42:00 | 14200 | COMPLETED | `0:0` | 00:31:47 | 20:53:24–21:25:11 |

Work folder on evo2: `~/work/p460.4-157-8d024f6d`.

## Harvest

Run on evo2 from `~/work/p460.4-157-8d024f6d` after the chain finished:

```sh
python3 scripts/harvest.py
```

Wrote 58,980 rows into `rows.tsv`, 43 summary rows into `summary.tsv` /
`summary.md`, and 215 round rows into `rounds.tsv`. All rows report
`host=EVO-X2`, `nproc=16`; the per-row `mhz` column ranges from 2000.0 to
3006.3 MHz (median 2965.9, p5 2000.0, p95 2984.5 over all 58,980 rows; 3,517
rows at the 2000.0 MHz idle floor — 498 gemm and 3,019 wakeup; qr/narrow/dot
have none). Power profile before and after every job: boost=0, governor
`performance`, max 3.0 GHz, online CPUs 0-15 (fixed throughout).

## Results

Arms: A = base `858b2908b04ce605d54574690e479a5a8747acb0`,
B = PR head `8d024f6d0dcc37578576dae62a1daa25c843b5ba`. Values are medians
over the five ABBA rounds (A B B A per round); B/A < 1 means B is faster.

| cell | row | T | variant | phase | unit | n_A | A med | A p5 | A p95 | n_B | B med | B p5 | B p95 | B/A | rounds B/A |
|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| qr | qr | 8 | n256_gap0 | first | us | 10 | 686.443 | 677.210 | 691.866 | 10 | 680.343 | 666.069 | 686.331 | 0.9911 | r1:0.9838,r2:0.9908,r3:0.9889,r4:1.0034,r5:0.9825 |
| qr | qr | 8 | n256_gap0 | later | us | 490 | 632.390 | 625.822 | 646.746 | 490 | 629.130 | 623.894 | 643.014 | 0.9948 | r1:0.9922,r2:0.9953,r3:0.9954,r4:0.9964,r5:0.9951 |
| qr | qr | 8 | n256_gap1 | first | us | 10 | 706.683 | 698.033 | 720.091 | 10 | 699.528 | 681.680 | 715.758 | 0.9899 | r1:0.9767,r2:1.0077,r3:0.9901,r4:0.9701,r5:0.9906 |
| qr | qr | 8 | n256_gap1 | later | us | 490 | 638.219 | 629.917 | 694.954 | 490 | 639.649 | 628.701 | 690.207 | 1.0022 | r1:1.0633,r2:1.0059,r3:1.0047,r4:0.9912,r5:1.0082 |
| qr | qr | 8 | n256_gap5 | first | us | 10 | 709.763 | 698.952 | 723.102 | 10 | 702.767 | 686.989 | 841.432 | 0.9901 | r1:0.9865,r2:0.9826,r3:0.9897,r4:1.1684,r5:0.9883 |
| qr | qr | 8 | n256_gap5 | later | us | 490 | 688.343 | 681.558 | 695.386 | 490 | 684.923 | 678.283 | 691.728 | 0.9950 | r1:0.9990,r2:0.9896,r3:0.9908,r4:0.9997,r5:0.9943 |
| qr | qr | 8 | n256_gap20 | first | us | 10 | 1100.746 | 741.368 | 1108.316 | 10 | 1049.923 | 858.878 | 1273.068 | 0.9538 | r1:0.9732,r2:1.1421,r3:0.7900,r4:0.9491,r5:1.3610 |
| qr | qr | 8 | n256_gap20 | later | us | 490 | 1565.951 | 1077.542 | 1588.576 | 490 | 1490.193 | 1031.735 | 1516.647 | 0.9516 | r1:0.9520,r2:0.9543,r3:0.9519,r4:0.9500,r5:0.9497 |
| qr | qr | 16 | n256_gap0 | first | us | 10 | 760.736 | 753.601 | 766.476 | 10 | 748.401 | 744.057 | 757.415 | 0.9838 | r1:0.9913,r2:0.9836,r3:0.9879,r4:0.9840,r5:0.9795 |
| qr | qr | 16 | n256_gap0 | later | us | 490 | 714.893 | 707.985 | 727.963 | 490 | 707.852 | 701.399 | 721.569 | 0.9902 | r1:0.9905,r2:0.9903,r3:0.9893,r4:0.9903,r5:0.9911 |
| qr | qr | 16 | n256_gap1 | first | us | 10 | 782.855 | 780.097 | 786.789 | 10 | 775.745 | 769.650 | 781.923 | 0.9909 | r1:0.9907,r2:0.9895,r3:0.9900,r4:0.9923,r5:0.9858 |
| qr | qr | 16 | n256_gap1 | later | us | 490 | 722.892 | 711.088 | 777.405 | 490 | 717.187 | 705.246 | 767.641 | 0.9921 | r1:1.0131,r2:0.9969,r3:1.0115,r4:0.9883,r5:0.9850 |
| qr | qr | 16 | n256_gap5 | first | us | 10 | 782.096 | 766.359 | 791.593 | 10 | 771.656 | 769.019 | 778.582 | 0.9867 | r1:0.9843,r2:0.9887,r3:0.9809,r4:0.9859,r5:1.0064 |
| qr | qr | 16 | n256_gap5 | later | us | 490 | 768.486 | 761.879 | 775.891 | 490 | 758.702 | 752.087 | 764.976 | 0.9873 | r1:0.9896,r2:0.9861,r3:0.9846,r4:0.9886,r5:0.9871 |
| qr | qr | 16 | n256_gap20 | first | us | 10 | 1021.813 | 823.246 | 1191.659 | 10 | 1113.981 | 835.513 | 1181.769 | 1.0902 | r1:1.2233,r2:0.8387,r3:0.9760,r4:1.0124,r5:1.1117 |
| qr | qr | 16 | n256_gap20 | later | us | 490 | 2214.287 | 1582.192 | 2400.210 | 490 | 1791.430 | 1125.777 | 1812.817 | 0.8090 | r1:0.8090,r2:0.8089,r3:0.8158,r4:0.8064,r5:0.8065 |
| qr | qr_first | 8 | n256_gap20 | - | us | 500 | 1540.636 | 1040.866 | 1565.829 | 500 | 1424.385 | 991.212 | 1503.594 | 0.9245 | r1:0.8958,r2:0.8894,r3:0.9248,r4:0.9401,r5:0.9440 |
| gemm | gemm | 2 | n64_gap0 | - | us | 2010 | 32.009 | 31.899 | 32.622 | 2010 | 29.319 | 29.239 | 29.449 | 0.9160 | r1:0.9157,r2:0.9174,r3:0.9148,r4:0.9154,r5:0.9161 |
| gemm | gemm | 2 | n128_gap0 | - | us | 2010 | 233.553 | 232.143 | 236.233 | 2010 | 231.153 | 229.543 | 234.404 | 0.9897 | r1:0.9889,r2:0.9913,r3:0.9886,r4:0.9885,r5:0.9916 |
| gemm | gemm | 2 | n256_gap0 | - | us | 610 | 1844.952 | 1838.827 | 1856.195 | 610 | 1844.152 | 1836.067 | 1855.389 | 0.9996 | r1:0.9994,r2:1.0015,r3:1.0003,r4:0.9986,r5:0.9974 |
| gemm | gemm | 2 | n512_gap0 | - | us | 610 | 14839.625 | 14823.061 | 14889.022 | 610 | 14846.005 | 14820.543 | 14908.785 | 1.0004 | r1:0.9998,r2:1.0017,r3:1.0022,r4:1.0031,r5:0.9985 |
| gemm | gemm | 2 | n1024_gap0 | - | us | 210 | 120367.082 | 120094.481 | 120771.110 | 210 | 120403.800 | 120234.336 | 120929.637 | 1.0003 | r1:1.0022,r2:1.0021,r3:1.0016,r4:0.9997,r5:1.0002 |
| gemm | gemm | 2 | n2048_gap0 | - | us | 90 | 1009928.826 | 1008729.424 | 1013306.261 | 90 | 1010608.135 | 1006416.067 | 1014229.447 | 1.0007 | r1:1.0005,r2:1.0008,r3:0.9994,r4:1.0025,r5:1.0020 |
| gemm | gemm | 4 | n64_gap0 | - | us | 2010 | 18.049 | 17.859 | 18.345 | 2010 | 15.559 | 15.340 | 15.779 | 0.8620 | r1:0.8649,r2:0.8616,r3:0.8547,r4:0.8653,r5:0.8628 |
| gemm | gemm | 4 | n128_gap0 | - | us | 2010 | 119.216 | 118.396 | 122.712 | 2010 | 116.577 | 115.686 | 119.829 | 0.9779 | r1:0.9785,r2:0.9789,r3:0.9766,r4:0.9767,r5:0.9787 |
| gemm | gemm | 4 | n256_gap0 | - | us | 610 | 926.871 | 923.481 | 937.699 | 610 | 926.271 | 921.355 | 935.215 | 0.9994 | r1:0.9987,r2:0.9995,r3:1.0010,r4:0.9968,r5:0.9997 |
| gemm | gemm | 4 | n512_gap0 | - | us | 610 | 7400.483 | 7389.985 | 7421.770 | 610 | 7400.193 | 7388.836 | 7429.684 | 1.0000 | r1:0.9993,r2:0.9993,r3:1.0018,r4:1.0001,r5:1.0012 |
| gemm | gemm | 4 | n1024_gap0 | - | us | 210 | 59923.388 | 59896.881 | 60162.713 | 210 | 59960.023 | 59901.906 | 60334.928 | 1.0006 | r1:1.0005,r2:1.0000,r3:1.0037,r4:1.0034,r5:0.9997 |
| gemm | gemm | 4 | n2048_gap0 | - | us | 90 | 503396.031 | 502641.205 | 504550.802 | 90 | 503562.812 | 502211.765 | 504769.696 | 1.0003 | r1:1.0002,r2:1.0004,r3:1.0008,r4:0.9999,r5:1.0006 |
| gemm | gemm | 8 | n64_gap0 | - | us | 2010 | 11.590 | 11.420 | 11.880 | 2010 | 9.050 | 8.869 | 9.260 | 0.7808 | r1:0.7739,r2:0.7826,r3:0.7889,r4:0.7793,r5:0.7804 |
| gemm | gemm | 8 | n128_gap0 | - | us | 2010 | 62.578 | 61.648 | 66.080 | 2010 | 59.578 | 59.038 | 62.648 | 0.9521 | r1:0.9483,r2:0.9528,r3:0.9501,r4:0.9585,r5:0.9522 |
| gemm | gemm | 8 | n256_gap0 | - | us | 610 | 467.830 | 464.109 | 487.176 | 610 | 464.611 | 460.990 | 474.161 | 0.9931 | r1:0.9945,r2:0.9948,r3:0.9917,r4:0.9924,r5:0.9919 |
| gemm | gemm | 8 | n512_gap0 | - | us | 610 | 3700.673 | 3689.111 | 3731.126 | 610 | 3693.533 | 3684.238 | 3708.853 | 0.9981 | r1:0.9978,r2:0.9995,r3:0.9970,r4:0.9979,r5:0.9984 |
| gemm | gemm | 8 | n1024_gap0 | - | us | 210 | 29870.012 | 29839.599 | 30211.084 | 210 | 29857.793 | 29834.651 | 29981.579 | 0.9996 | r1:0.9977,r2:0.9998,r3:0.9992,r4:1.0022,r5:1.0017 |
| gemm | gemm | 8 | n2048_gap0 | - | us | 90 | 249680.048 | 248485.823 | 251213.766 | 90 | 249499.799 | 248234.981 | 250982.604 | 0.9993 | r1:0.9974,r2:0.9953,r3:0.9988,r4:1.0005,r5:1.0013 |
| narrow | narrow | 16 | wide16_narrow2 | - | ns | 10 | 3090.028 | 3059.257 | 3163.225 | 10 | 598.533 | 591.085 | 610.275 | 0.1937 | r1:0.1948,r2:0.1936,r3:0.1895,r4:0.1933,r5:0.1960 |
| narrow | narrow | 16 | wide16_narrow4 | - | ns | 10 | 3166.535 | 3141.470 | 3235.775 | 10 | 650.900 | 634.173 | 666.725 | 0.2056 | r1:0.2084,r2:0.2016,r3:0.2016,r4:0.2059,r5:0.2060 |
| narrow | narrow | 16 | wide16_narrow8 | - | ns | 10 | 3461.065 | 3400.950 | 3519.335 | 10 | 985.245 | 927.283 | 996.505 | 0.2847 | r1:0.2726,r2:0.2848,r3:0.2838,r4:0.2873,r5:0.2794 |
| dot | dot_general_into | 1 | c64_400x12x4 | - | ns | 10 | 2231.855 | 2222.247 | 2239.768 | 10 | 2224.130 | 2216.455 | 2233.213 | 0.9965 | r1:0.9954,r2:0.9945,r3:0.9950,r4:0.9993,r5:1.0024 |
| dot | dot_general_into | 2 | c64_400x12x4 | - | ns | 10 | 4939.693 | 4891.249 | 4975.663 | 10 | 2330.278 | 2313.727 | 2365.663 | 0.4717 | r1:0.4703,r2:0.4806,r3:0.4696,r4:0.4722,r5:0.4711 |
| dot | dot_general_into | 4 | c64_400x12x4 | - | ns | 10 | 4762.173 | 4731.278 | 4780.560 | 10 | 2165.780 | 2116.173 | 2216.120 | 0.4548 | r1:0.4563,r2:0.4515,r3:0.4575,r4:0.4527,r5:0.4582 |
| wakeup | open | 16 | open_gap20ms | - | us | 4010 | 690.724 | 520.376 | 932.138 | 4010 | 481.304 | 335.708 | 687.822 | 0.6968 | r1:0.6934,r2:0.7008,r3:0.6950,r4:0.6988,r5:0.6896 |
| wakeup | open | 16 | open_gap200ms | - | us | 4010 | 687.664 | 403.521 | 901.566 | 4010 | 479.180 | 278.888 | 641.657 | 0.6968 | r1:0.6961,r2:0.6947,r3:0.6954,r4:0.6998,r5:0.7001 |

Before → after (B/A medians):

- **narrow** (16-wide team, narrow width 2/4/8): 3090.0 → 598.5 ns
  (0.194x), 3166.5 → 650.9 ns (0.206x), 3461.1 → 985.2 ns (0.285x) —
  narrow-team entry cost cut 3.5–5.2x.
- **dot** (tenferro `dot_general_read_into` (400x12)(12x4) c64): 1T
  2231.9 → 2224.1 ns (0.9965x, parity); 2T 4939.7 → 2330.3 ns (0.4717x);
  4T 4762.2 → 2165.8 ns (0.4548x) — multi-thread dot is ~2.1–2.2x faster.
- **gemm** (f64 64–2048 at 2/4/8T): small n improved (n64: 2T 32.01 → 29.32
  us 0.916x, 4T 18.05 → 15.56 us 0.862x, 8T 11.59 → 9.05 us 0.781x; n128
  0.952–0.990x); n>=256 within 0.7% of parity (0.993–1.001x).
- **qr** (colmat QR 256 f64, gaps 0/1/5/20 ms, 8/16T): gaps 0/1/5 ms are
  within ~1–2% of parity (0.984–1.002x); gap 20 ms later rows
  1566.0 → 1490.2 us (8T, 0.9516x) and 2214.3 → 1791.4 us (16T, 0.8090x);
  `qr_first` (8T, first call after 20 ms) 1540.6 → 1424.4 us (0.9245x).
- **wakeup** (16T, team `open`): 20 ms gap 690.7 → 481.3 us (0.6968x);
  200 ms gap 687.7 → 479.2 us (0.6968x). **8T wakeup rows missing** (see Cells).

### Ratios > 1.03 (named)

- **Per-cell median:** only `qr` 16T `n256_gap20` `first` = **1.0902**
  (1021.8 → 1114.0 us; first-launch row, high round spread: r1 1.2233,
  r2 0.8387, r3 0.9760, r4 1.0124, r5 1.1117).
- **Per-round ratios > 1.03 (medians of the other rows are <= 1.03):**
  `qr` 8T `n256_gap1` `later` r1 1.0633; `qr` 8T `n256_gap5` `first` r4
  1.1684; `qr` 8T `n256_gap20` `first` r2 1.1421 and r5 1.3610 (per-cell
  median 0.9538); `qr` 16T `n256_gap20` `first` r1 1.2233 and r5 1.1117.

## Files

- `rows.tsv` — 58,980 harvested raw/summary rows (20-column probe format).
- `summary.tsv`, `summary.md` — 43 per-cell summary rows (medians, p5/p95,
  B/A, per-round B/A, host, MHz, nproc, binary sha256).
- `rounds.tsv` — 215 per-round A/B medians.
- `jobs.tsv`, `dry-runs.tsv`, `sync_and_submit.sh` — job manifest and submit
  provenance.
- `probe/`, `scripts/` — probe harness source and build/cell/harvest scripts.
- `logs/` — sanitized Slurm stdout/stderr (`11239`–`11245`), cell logs,
  idle-gate logs, power checks and submit logs.

## Not covered

- **Missing 8-thread wake-up cell:** job `11244` ran, but its `cells/wakeup.tsv`
  was overwritten by job `11245`; no 8T wakeup raw/summary rows exist. The
  owner read them before they were lost: 264 → 173 us (B/A ≈ 0.655), 10 runs
  each side, for both the 20 ms and 200 ms wake-up gaps; these numbers are the
  owner's reading, not in the committed rows. No rerun (owner 2026-01-02
  22:15); the template is changed so one file per job (separate change, not in
  this PR).
- No released-crate `threadteam 0.7.6` arm: both arms were built from source
  trees (`src/threadteam-base` at `858b2908`, `src/threadteam-head` at
  `8d024f6d`), both reporting version 0.7.6.
- No foreign-load arm: all runs were on an exclusive host (`--exclusive`,
  idle gate worst CPU busy <= 0.05 before every ABBA round).
