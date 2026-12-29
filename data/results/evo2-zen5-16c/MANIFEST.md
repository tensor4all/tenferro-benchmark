# evo2-zen5-16c CPU baseline: Slurm job ↔ cell ↔ run directory

- tenferro-rs pin: `d87a554ba64117525dd5c2415b373f8ebd09891c` (`pins/tenferro-rs.rev`; `tenferro_rs.commit` in every `run*.yaml` below)
- harness revision: `dbd9363376bb7a02fe707553adf3a41af665ea6a` (`harness.commit` in every `run*.yaml` below)

| Slurm job | Cell | Run directory (under `data/results/evo2-zen5-16c/cpu/`) | Job id read from |
| --- | --- | --- | --- |
| 15 | `einsum-t1` | `einsum/20261212_121319` | `run.yaml` `environment.env.SLURM_JOB_ID` |
| 16 | `einsum-t4` | `einsum/20261212_130501` | `run.yaml` `environment.env.SLURM_JOB_ID` |
| 17 | `einsum-t8` | `einsum/20261212_133536` | `run.yaml` `environment.env.SLURM_JOB_ID` |
| 18 | `fft` | `fft/20261212_125854` | `run.yaml`, `run_t1.yaml`, `run_t4.yaml` |
| 19 | `small_work` | `small_work/20261212_035941` | `run.yaml`, `run_t1.yaml`, `run_t4.yaml`, `run_t8.yaml` |
| 20 | `session_matrix` | `session_matrix/20261212_040303` | `run.yaml`, `run_t1.yaml`, `run_t4.yaml`, `run_t8.yaml` |
| 21 | `overhead_smoke` | `overhead_smoke/20261212_040449` | `run.yaml`, `run_t1.yaml` |
| 22 | `public_api` | `public_api/20261212_140410` | `run.yaml`, `run_t4.yaml`, `run_t8.yaml` |
| 23 | `perf_issues` | `perf_issues/20261212_052431` | `run.yaml`, `run_t1.yaml`, `run_t4.yaml`, `run_t8.yaml` |

The `latency` cell was added to the weekly set after this baseline; its recorded
runs are `latency/365` and `latency/593` (job ids in `run.yaml`).

## 2026-12-21 weekly refresh

- tenferro-rs pin: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd` (`pins/tenferro-rs.rev`; `tenferro_rs.commit` in every `run*.yaml` below)
- harness revision: `095725c5f9f4898ca9eab0a08d28fd04093d2093` (`harness.commit` in every `run*.yaml` below)

| Slurm job | Cell | Run directory (under `data/results/evo2-zen5-16c/cpu/`) | Job id read from |
| --- | --- | --- | --- |
| 830 | `einsum-t1` | `einsum/20261221_093411` | `run.yaml` `environment.env.SLURM_JOB_ID` |
| 831 | `einsum-t4` | `einsum/20261221_101900` | `run.yaml` `environment.env.SLURM_JOB_ID` |
| 832 | `einsum-t8` | `einsum/20261221_105046` | `run.yaml` `environment.env.SLURM_JOB_ID` |
| 833 | `fft` | `fft/20261221_092728` | `run.yaml`, `run_t1.yaml`, `run_t4.yaml` |
| 834 | `small_work` | `small_work/20261221_002815` | `run.yaml`, `run_t1.yaml`, `run_t4.yaml`, `run_t8.yaml` |
| 835 | `session_matrix` | `session_matrix/20261221_003158` | `run.yaml`, `run_t1.yaml`, `run_t4.yaml`, `run_t8.yaml` |
| 836 | `overhead_smoke` | `overhead_smoke/20261221_003343` | `run.yaml`, `run_t1.yaml` |
| 837 | `public_api` | `public_api/20261221_111854` | `run.yaml`, `run_t4.yaml`, `run_t8.yaml` |
| 838 | `perf_issues` | `perf_issues/20261221_024018` | `run.yaml`, `run_t1.yaml`, `run_t4.yaml`, `run_t8.yaml` |
| 825 | `latency` | `latency/825` | `run.yaml`, `run_t1.yaml`, `run_t8.yaml` |

## 2026-12-21 weekly refused cells (re-run, p178.2)

The 2026-12-21 weekly attempts jobs 802-809 and 816-824 were refused by the
evo2 staging guard (tenferro-benchmark#674) before collecting any row; job 810
(`perf_issues`) failed separately on `mwe/cpu_followup/Cargo.lock` under
`--locked` and is not a staging refusal. The refused cells were re-measured
once each at the same pin (`4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`) after the
guard fix. Six cells reuse saved runs from jobs 1052, 1464-1467 and 1472
(harness `43d0c6c4349dc7d5e7b73123902b112c109f4486`); three were re-run on
2026-12-26 (jobs 4076-4078, harness `456473f66b52bbf86b20c409cffc29d907b219ba`).

| tenferro-rs revision (40-hex) | Refused job(s) | Cell | Re-run job | Harness revision (40-hex) | Run directory (under `data/results/evo2-zen5-16c/cpu/`) | Source |
| --- | ---: | --- | ---: | --- | --- | --- |
| `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd` | 802, 816 | `einsum-t1` | 1464 | `43d0c6c4349dc7d5e7b73123902b112c109f4486` | `einsum/20261223_175340` | reused |
| `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd` | 803, 817 | `einsum-t4` | 1465 | `43d0c6c4349dc7d5e7b73123902b112c109f4486` | `einsum/20261223_183818` | reused |
| `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd` | 804, 818 | `einsum-t8` | 1466 | `43d0c6c4349dc7d5e7b73123902b112c109f4486` | `einsum/20261223_190908` | reused |
| `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd` | 805, 819 | `fft` | 4076 | `456473f66b52bbf86b20c409cffc29d907b219ba` | `fft/20261226_064317` | redone 2026-12-26 |
| `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd` | 806, 820 | `small_work` | 4077 | `456473f66b52bbf86b20c409cffc29d907b219ba` | `small_work/20261225_214407` | redone 2026-12-26 |
| `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd` | 807, 821 | `session_matrix` | 4078 | `456473f66b52bbf86b20c409cffc29d907b219ba` | `session_matrix/20261225_214755` | redone 2026-12-26 |
| `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd` | 808, 822 | `overhead_smoke` | 1052 | `43d0c6c4349dc7d5e7b73123902b112c109f4486` | `overhead_smoke/20261221_105417` | reused |
| `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd` | 809, 823 | `public_api` | 1467 | `43d0c6c4349dc7d5e7b73123902b112c109f4486` | `public_api/20261223_193713` | reused |
| `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd` | 824 | `perf_issues` | 1472 | `43d0c6c4349dc7d5e7b73123902b112c109f4486` | `perf_issues/20261223_130317` | reused |

## 2026-12-28 weekly refresh (p337.2)

- tenferro-rs pin: `99666418ed3522d8b4369101ccf3826fdb006a39` (`pins/tenferro-rs.rev`; `tenferro_rs.commit` in every `run*.yaml` below)
- tenferro-sci-rs pin: `50d51c00bcb2fad2f39cae63442c1686976bd556` (`pins/tenferro-sci-rs.rev`)
- harness revision: `47ca37719f06c673a46a8f43f6b7cfe4cd7f9f11` (`harness.commit` in every `run*.yaml` below)
- campaign dir on `evo2`: `/home/shinaoka/work/evo2-weekly-2026-12-28/run-20261228T152434Z`

| tenferro-rs revision (40-hex) | Slurm job | Cell | Run directory (under `data/results/evo2-zen5-16c/cpu/`) | Job id read from |
| --- | ---: | --- | --- | --- |
| `99666418ed3522d8b4369101ccf3826fdb006a39` | 8676 | `einsum-t1` | `einsum/20261229_034422` | `run.yaml` `environment.env.SLURM_JOB_ID` |
| `99666418ed3522d8b4369101ccf3826fdb006a39` | 8677 | `einsum-t4` | `einsum/20261229_042749` | `run.yaml` `environment.env.SLURM_JOB_ID` |
| `99666418ed3522d8b4369101ccf3826fdb006a39` | 8678 | `einsum-t8` | `einsum/20261229_045751` | `run.yaml` `environment.env.SLURM_JOB_ID` |
| `99666418ed3522d8b4369101ccf3826fdb006a39` | 8679 | `fft` | `fft/20261229_052544` | `run.yaml`, `run_t1.yaml`, `run_t4.yaml` |
| `99666418ed3522d8b4369101ccf3826fdb006a39` | 8680 | `small_work` | `small_work/20261228_202633` | `run.yaml`, `run_t1.yaml`, `run_t4.yaml`, `run_t8.yaml` |
| `99666418ed3522d8b4369101ccf3826fdb006a39` | 8681 | `session_matrix` | `session_matrix/20261228_203102` | `run.yaml`, `run_t1.yaml`, `run_t4.yaml`, `run_t8.yaml` |
| `99666418ed3522d8b4369101ccf3826fdb006a39` | 8682 | `overhead_smoke` | `overhead_smoke/20261228_203249` | `run.yaml`, `run_t1.yaml` |
| `99666418ed3522d8b4369101ccf3826fdb006a39` | 8683 | `public_api` | `public_api/20261229_053308` | `run.yaml`, `run_t4.yaml`, `run_t8.yaml` |
| `99666418ed3522d8b4369101ccf3826fdb006a39` | 8684 | `perf_issues` | `perf_issues/20261228_205505` | `run.yaml`, `run_t1.yaml`, `run_t4.yaml`, `run_t8.yaml` |
| `99666418ed3522d8b4369101ccf3826fdb006a39` | 8685 | `latency` | `latency/8685` | `run.yaml`, `run_t1.yaml`, `run_t8.yaml` |

## 2026-12-26 p43.6 CPU public_api re-collection

- tenferro-rs revision (40-hex): `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`
- harness revision (40-hex): `3b6edad70aca6b33b4a4e9c249d4e260b2ffd030`
- host: `EVO-X2`, nproc 16, boost off, governor `performance`, `scaling_max_freq=3000000` kHz (3.0 GHz cap)
- campaign dir on `evo2`: `/home/shinaoka/work/p43.6/run-20261225T2105Z`

| tenferro-rs revision (40-hex) | Slurm job | Cell | Run directory (under `data/results/evo2-zen5-16c/cpu/`) | Job id read from |
| --- | ---: | --- | --- | --- |
| `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd` | 4062 | `public_api` | `public_api/20261226_090438` | `run.yaml` `environment.env.SLURM_JOB_ID` |

## 2026-12-29 sampled-einsum CPU rows (p2.30)

- tenferro-rs pin: `99666418ed3522d8b4369101ccf3826fdb006a39` (`tenferro_rs.commit` in every `run*.yaml` below)
- tenferro-sci-rs pin: `50d51c00bcb2fad2f39cae63442c1686976bd556` (`pins/tenferro-sci-rs.rev`)
- harness revision: `3aef3609c5e86070e9ca0509c145af672ea96888` (`harness.commit` in every `run*.yaml` below)
- campaign dir on `evo2`: `/home/shinaoka/work/p2.30-sampled-einsum`

| tenferro-rs revision (40-hex) | Slurm job | Cell | Run directory (under `data/results/evo2-zen5-16c/cpu/`) | Job id read from |
| --- | ---: | --- | --- | --- |
| `99666418ed3522d8b4369101ccf3826fdb006a39` | 8980 | `n30m14_b10_c64` t1 | `sampled_einsum/20261229_024813` | `run.yaml` `environment.env.SLURM_JOB_ID`, `meta.txt` |
| `99666418ed3522d8b4369101ccf3826fdb006a39` | 8983 | `n30m14_b10_c64` t16 | `sampled_einsum/20261229_042837` | `run.yaml` `environment.env.SLURM_JOB_ID`, `meta.txt` |
| `99666418ed3522d8b4369101ccf3826fdb006a39` | 8984 | `n30m14_b100_c64` t16 | `sampled_einsum/20261229_042915` | `run.yaml` `environment.env.SLURM_JOB_ID`, `meta.txt` |

## 2026-12-29 p41.1 CPU public_api trace rows

- tenferro-rs revision (40-hex): `99666418ed3522d8b4369101ccf3826fdb006a39` (`tenferro_rs.commit` in `run*.yaml`)
- harness revision (40-hex): `517731e41d64b19a255bd6e643bcf57aaacdf938` (`harness.commit` in `run*.yaml`)
- host: `EVO-X2`, nproc 16, boost off, governor `performance`, `scaling_max_freq=3000000` kHz (3.0 GHz cap)
- campaign dir on `evo2`: `/home/shinaoka/work/p41.1-trace/99666418/run-20261229T144237Z`

| tenferro-rs revision (40-hex) | Slurm job | Cell | Run directory (under `data/results/evo2-zen5-16c/cpu/`) | Job id read from |
| --- | ---: | --- | --- | --- |
| `99666418ed3522d8b4369101ccf3826fdb006a39` | 9566 | `public_api` | `public_api/20261229_234704` | `run.yaml` `environment.env.SLURM_JOB_ID` |
