# `83a7384251d3dccba3f863c2c63f8d038e4fce92`: strided-rs#639 acceptance on evo2 (`aada6c42ebe02eca44fb9db959770b222d4eb222` vs `6fed7949cf7d6cb5ecdf5ac0b67f596b2bbd062c`)

Record for the lead-tensor4all-core measurement request for
`tensor4all/strided-rs#639` (`perf(strided-nn): batch row logs and keep
short-row maxima in registers`), measured on the quiet evo2 host with
before/after alternating. **All 11 acceptance cases are faster on the `after`
side**: `after / before` medians are `0.5856`–`0.9674` (geomean `0.7838`,
median `0.7849`), no case regresses, and no case is above `1.0`.

- **Measured `after` revision (40-hex):** `aada6c42ebe02eca44fb9db959770b222d4eb222`
  (head of `tensor4all/strided-rs#639`, read with REST at measurement time)
  with `[patch.crates-io]` on the strided-rs checkout at that head, built
  against `tensor4all/tenferro-rs` `83a7384251d3dccba3f863c2c63f8d038e4fce92`.
- **Measured `before` revision (40-hex):** `6fed7949cf7d6cb5ecdf5ac0b67f596b2bbd062c`
  (`strided-rs` `main`, 0.19.5; PR #639 base `base.sha`), same `tenferro-rs`
  `83a7384251d3dccba3f863c2c63f8d038e4fce92` and same `[patch.crates-io]`
  mechanism. This is the corrected main-0.19.5 before arm, not `0.19.3`.
- **Tenferro own-kernel arm:** `tensor4all/tenferro-rs` `main`
  `ed618c19c46289567f666af17cdf688dce73d639` (the `reference`/`before` arm of
  the merged record `tensor4all/tenferro-benchmark#719`, same evo2 host and
  harness). Its f64 `log_softmax`/`masked_log_softmax` forward paths run
  tenferro's own `crates/tenferro-cpu/src/softmax.rs` kernel, not strided-nn's
  `row::softmax_row_forward`. The 11 tenferro-kernel values below are the
  recorded `#719` numbers read from
  `data/perf/2026-12-29-3342-softmax-row-strided634-83a73842/README.md`
  ("Cases `> 1.05`" table, `before med ns`), measured on the same host EVO-X2
  with the same bench `bench_sha256=3b289690c962ca7d778ee1827c96b6e8311a4e62583d9d323cc3d76b78c48a2e`,
  1 thread (`cpus=0`), f64; they are not a new measurement (job `10023` did not
  re-run the tenferro own-kernel arm).
- **Branch / main:** strided-rs PR #639 head `aada6c42` contains `main`
  `6fed7949` (ancestor verified). tenferro-rs `83a73842` is the PR #3342 head
  and does not contain `main` (same harness baseline as the `#636`/`#638`
  records).
- **Harness revision:** `tenferro-benchmark`
  `551406f869d5808d5f1f0288275a5013942480af` (scripts staged in
  `2f855368da18b9f728e485e8fbc99977e3907e3b`; the measurement ran from the
  evo2 harness checkout at `551406f8`). Benchmark
  `crates/tenferro-ad/benches/softmax_row.rs` is byte-identical to `#636`/`#638`
  (`bench_sha256=3b289690c962ca7d778ee1827c96b6e8311a4e62583d9d323cc3d76b78c48a2e`).
- **Path dependency drift:** `tenferro-rs` `83a73842` resolves the strided
  crates to `0.19.3`; fixed inside the slot with `[patch.crates-io]` path
  dependencies to the strided-rs checkout under test and `cargo update`, so both
  sides resolve strided-* to `0.19.5` at their respective checkout
  (`Cargo.lock` sha256 `bffd5a1eff1ecf808fcd8afb1130090d728bacc98d32a00ff70e2ad2544e137c`
  on both sides, same as `#638`).
- **Host / environment:** `EVO-X2` (`evo2`, AMD Ryzen AI MAX+ 395, Zen 5 /
  AVX-512), `nproc=16`, `nproc_all=16` (SMT off), `boost=0` (per-cpu, 16 CPUs;
  `whole_host=0`), `scaling_max_freq=3000000`, `governor=performance`, 1 thread
  (`cpus=0`, pinned with `taskset -c 0`), `rustc 1.100.1 (20ddd0171 2026-11-25)`
  (`commit-hash=20ddd01716a87c0fcf06ae4752d85a4abc15bcdf`), `cargo 1.100.1
  (3acc79c0c 2026-11-05)`. Across all 88 rows `mhz_min=2953.9`,
  `mhz_median` range `2963.2`–`2982.2` MHz (`0` rows below `2850 MHz`).
- **Slurm / cells:** `partition=perf`, `--exclusive`, build job `10022`
  (exit 0, `12:37:08`–`12:41:49`), one cell job `10023` (exit 0,
  `12:41:50`–`13:02:15`, 20m26s) gated `afterok:10022`. The single cell job ran
  all 11 cases for 1T in four alternating ABBA rounds in the same job:
  `before r1`, `after r1`, `after r2`, `before r2`, `before r3`, `after r3`,
  `after r4`, `before r4` (8 process starts, ~150s per round, 88 Criterion
  rows, 11 paired cases). All 8 rounds passed the idle gate on attempt 1;
  `loadavg_start` was elevated only at `before r1` (7.97, decaying host load
  after preceding jobs) while the `cpus=0` idle gate passed and `before r1`
  medians are consistent with the other rounds (per-case four-round spread
  `0.13%`–`3.14%`).
- **Raw Criterion output:** retained under `~/work/p376.1-strided639/` on
  `evo2` (rows, logs, sbatch scripts, job ids); only the per-round summaries,
  metadata, and aggregated tables below are committed.

## Acceptance (evo2, axis 0, f64, 1 thread, median ns)

`before` = strided-rs `6fed7949cf7d6cb5ecdf5ac0b67f596b2bbd062c` (0.19.5 main);
`after` = strided-rs PR #639 head `aada6c42ebe02eca44fb9db959770b222d4eb222`.
Medians are across the four alternating rounds; spread is `(max - min) / median`
of those four round medians.

| case | before med ns | after med ns | after / before | before rounds ns (spread) | after rounds ns (spread) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `log_softmax` 16x16 `eager_forward` | 2,757.3 | 1,614.8 | 0.5856 | 2725.5–2787.9 (2.26%) | 1598.8–1622.0 (1.44%) |
| `log_softmax` 16x16 `traced_forward` | 3,292.4 | 2,196.8 | 0.6672 | 3233.1–3321.1 (2.67%) | 2175.7–2231.5 (2.54%) |
| `log_softmax` 16x16 `traced_forward_backward` | 8,108.6 | 5,784.6 | 0.7134 | 7985.3–8195.9 (2.60%) | 5734.2–5911.2 (3.06%) |
| `masked_log_softmax` 16x16 `eager_forward` | 3,171.2 | 2,101.6 | 0.6627 | 3135.5–3196.1 (1.91%) | 2092.5–2122.7 (1.44%) |
| `masked_log_softmax` 16x16 `traced_forward` | 4,064.5 | 3,080.6 | 0.7579 | 3985.2–4109.7 (3.06%) | 3037.9–3117.9 (2.60%) |
| `masked_log_softmax` 16x16 `traced_forward_backward` | 9,600.6 | 7,536.0 | 0.7849 | 9593.7–9605.9 (0.13%) | 7515.0–7729.2 (2.84%) |
| `log_softmax` 1024x1024 `eager_forward` | 1,274,165.2 | 1,174,317.1 | 0.9216 | 1271566.5–1285300.5 (1.08%) | 1172529.0–1180335.8 (0.66%) |
| `log_softmax` 1024x1024 `traced_forward` | 1,249,110.9 | 1,152,312.8 | 0.9225 | 1245092.4–1261270.7 (1.30%) | 1146357.8–1159972.1 (1.18%) |
| `log_softmax` 1024x1024 `traced_forward_backward` | 4,121,878.7 | 3,987,548.7 | 0.9674 | 4071676.4–4148384.2 (1.86%) | 3967363.4–4018236.5 (1.28%) |
| `masked_log_softmax` 1024x1024 `eager_forward` | 1,452,381.6 | 1,228,023.0 | 0.8455 | 1443393.9–1465727.8 (1.54%) | 1217541.7–1232068.7 (1.18%) |
| `masked_log_softmax` 1024x1024 `traced_forward_backward` | 5,266,313.1 | 4,726,504.7 | 0.8975 | 5160656.3–5326007.5 (3.14%) | 4688403.9–4915468.1 (4.80%) |

All 11 paired cases: geomean `0.7838`, median `0.7849`, min `0.5856`, max
`0.9674`; `0/11` above `1.05` and `0/11` slower than `before` (main 0.19.5).

## Tenferro own kernel vs strided-nn

Tenferro kernel = `tenferro-rs` `main`
`ed618c19c46289567f666af17cdf688dce73d639` (recorded `#719` reference arm,
EVO-X2, 1T, f64, same harness). Strided-nn 0.19.5 and new are this run's
medians from job `10023`. Ratio is `strided / tenferro` (lower is faster).

| case | tenferro kernel ns | strided-nn 0.19.5 ns | 0.19.5 / tenferro | strided-nn new ns | new / tenferro |
| --- | ---: | ---: | ---: | ---: | ---: |
| `log_softmax` 16x16 `eager_forward` | 2,015.9 | 2,757.3 | 1.3678 | 1,614.8 | 0.8010 |
| `log_softmax` 16x16 `traced_forward` | 2,519.6 | 3,292.4 | 1.3067 | 2,196.8 | 0.8719 |
| `log_softmax` 16x16 `traced_forward_backward` | 6,574.2 | 8,108.6 | 1.2334 | 5,784.6 | 0.8799 |
| `masked_log_softmax` 16x16 `eager_forward` | 2,423.6 | 3,171.2 | 1.3085 | 2,101.6 | 0.8671 |
| `masked_log_softmax` 16x16 `traced_forward` | 3,390.7 | 4,064.5 | 1.1987 | 3,080.6 | 0.9085 |
| `masked_log_softmax` 16x16 `traced_forward_backward` | 8,248.4 | 9,600.6 | 1.1639 | 7,536.0 | 0.9136 |
| `log_softmax` 1024x1024 `eager_forward` | 1,189,101.0 | 1,274,165.2 | 1.0715 | 1,174,317.1 | 0.9876 |
| `log_softmax` 1024x1024 `traced_forward` | 1,213,709.7 | 1,249,110.9 | 1.0292 | 1,152,312.8 | 0.9494 |
| `log_softmax` 1024x1024 `traced_forward_backward` | 3,976,791.5 | 4,121,878.7 | 1.0365 | 3,987,548.7 | 1.0027 |
| `masked_log_softmax` 1024x1024 `eager_forward` | 1,361,852.0 | 1,452,381.6 | 1.0665 | 1,228,023.0 | 0.9017 |
| `masked_log_softmax` 1024x1024 `traced_forward_backward` | 4,911,113.6 | 5,266,313.1 | 1.0723 | 4,726,504.7 | 0.9624 |

The new head does **not** beat the tenferro own kernel on all 11 cases: it is
faster in 10/11 (`0.8010`–`0.9876`) and at parity in the remaining
`log_softmax/1024x1024/axis0/traced_forward_backward` (`1.0027`, +0.27%).
Across the 11 cases the `new / tenferro` geomean is **0.9115** (median
`0.9085`, range `0.8010`–`1.0027`).

## Per-round medians (ns)

| case | before r1 | before r2 | before r3 | before r4 | after r1 | after r2 | after r3 | after r4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `log_softmax` 16x16 `eager_forward` | 2787.9 | 2775.9 | 2725.5 | 2738.7 | 1609.7 | 1622.0 | 1619.8 | 1598.8 |
| `log_softmax` 16x16 `traced_forward` | 3310.8 | 3273.9 | 3233.1 | 3321.1 | 2200.7 | 2192.8 | 2175.7 | 2231.5 |
| `log_softmax` 16x16 `traced_forward_backward` | 8195.9 | 8136.7 | 7985.3 | 8080.6 | 5832.8 | 5736.5 | 5911.2 | 5734.2 |
| `masked_log_softmax` 16x16 `eager_forward` | 3196.1 | 3182.4 | 3135.5 | 3159.9 | 2092.5 | 2099.0 | 2122.7 | 2104.1 |
| `masked_log_softmax` 16x16 `traced_forward` | 4109.7 | 4070.5 | 4058.5 | 3985.2 | 3065.3 | 3037.9 | 3095.8 | 3117.9 |
| `masked_log_softmax` 16x16 `traced_forward_backward` | 9593.7 | 9603.0 | 9605.9 | 9598.3 | 7538.8 | 7533.1 | 7515.0 | 7729.2 |
| `log_softmax` 1024x1024 `eager_forward` | 1285300.5 | 1276099.0 | 1271566.5 | 1272231.5 | 1180335.8 | 1173803.2 | 1172529.0 | 1174831.0 |
| `log_softmax` 1024x1024 `traced_forward` | 1261270.7 | 1252284.7 | 1245092.4 | 1245937.1 | 1153699.2 | 1159972.1 | 1146357.8 | 1150926.3 |
| `log_softmax` 1024x1024 `traced_forward_backward` | 4148384.2 | 4131261.1 | 4071676.4 | 4112496.3 | 3967363.4 | 4018236.5 | 3979160.7 | 3995936.6 |
| `masked_log_softmax` 1024x1024 `eager_forward` | 1465727.8 | 1458749.3 | 1443393.9 | 1446014.0 | 1230625.9 | 1232068.7 | 1217541.7 | 1225420.1 |
| `masked_log_softmax` 1024x1024 `traced_forward_backward` | 5326007.5 | 5243462.9 | 5160656.3 | 5289163.3 | 4720106.5 | 4732902.8 | 4915468.1 | 4688403.9 |

Both sides were built and measured in the same Slurm job (`10023`) with job
`10022` as build parent; no case failed to run.
