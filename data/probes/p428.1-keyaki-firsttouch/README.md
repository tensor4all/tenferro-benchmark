# p428.1 — keyaki first-touch & strip-splitting reference measurements (`tenferro-rs#3527`, `t4a-private-gemm-x86#71`)

## 1. Revisions, builds, and Slurm jobs

### Source revisions (40-hex Git SHAs)

- **`tensor4all/tenferro-rs` `main` before (`main_base`)**: `fe8ea54f856cb3fc66ad4168a4fc90422310e2fa`
- **`tensor4all/tenferro-rs` `main` PR #3529 (`main_proto`)**: `16ae10cd63ebf643d893cce5940b55f263aa1d8b`
- **`tensor4all/tenferro-rs` `redesign/one-route` PR #3530 (`oneroute_proto`)**: `4ab55ac3c1166c448cb0a168916afe928d67d2ca` (with `tensor4all/strided-rs` patched at `05e1942ea5cf83d552a81499f5bfec75841e7a39`)
- **`tensor4all/t4a-private-gemm-x86` #71 (`gemm71`)**: `6330e804800ab07eaeb61c263599cb8ea14598a7`
- **Baseline GEMM crate (registry)**: `crates.io:t4a-private-gemm-x86@0.1.34` (locked by package SHA-256 in `locks/Cargo.main_base.lock`, `locks/Cargo.main_proto.lock`, and `locks/Cargo.oneroute_proto.lock`)

### Built binaries & lockfiles (6 release builds on `keyaki`)

All six binaries were compiled in `--release` mode on `keyaki` with `rustc 1.100.0 (0ef1bc386 2026-11-09)` / `cargo 1.100.0 (3acc79c0c 2026-11-05)`. Full lockfiles are archived in `locks/Cargo.<build_label>.lock` and recorded in `results/binaries_sha256.tsv`. No binaries are committed.

| build_label | bin_sha256 | lock_sha256 | git_head | gemm_head |
| --- | --- | --- | --- | --- |
| `gemm71` | `d8f64949b1b903a17cfe1ba3c2a182193be02553dc4b26b2964668090f2acd54` | `c75223f324882ba14ee5804161eab048d574d5d84152be8c824e2d8ee9c76e77` | `6330e804800ab07eaeb61c263599cb8ea14598a7` | `6330e804800ab07eaeb61c263599cb8ea14598a7` |
| `main_base` | `49446025653419d37158fd96d1e049ce156a3527e161f4ea0f42a6e73b7349e8` | `34a8ff1e0ead6066acdc975da85dd9878fca666465cfc49a282534ab9155d927` | `fe8ea54f856cb3fc66ad4168a4fc90422310e2fa` | `crates.io:t4a-private-gemm-x86@0.1.34` |
| `main_proto` | `15d0518517135855313ab082aee1416fb2390c5e04a82ba3e97b093592b24661` | `8e392c82100543612bf930465b3931560b244b03cf5e49fb0413cae74e5c028c` | `16ae10cd63ebf643d893cce5940b55f263aa1d8b` | `crates.io:t4a-private-gemm-x86@0.1.34` |
| `main_proto_71` | `501d1a75e1af54e0fc62eb5dc13f0f591d4ee4a697dfcf81abffa32979480fd6` | `a96c459145ce41d9f59659b32b37b86c2e8584261482b3a700ad8e8f9836aedd` | `16ae10cd63ebf643d893cce5940b55f263aa1d8b` | `6330e804800ab07eaeb61c263599cb8ea14598a7` |
| `oneroute_proto` | `4e26bc62b178c9e89c255b0021f5f448e2fa8bf52624a80d756de06f7e73e5a7` | `82f4ae1b60e9953b65e70f3675e9149e9200c6be177764c75aece4a4ee8ea4a2` | `4ab55ac3c1166c448cb0a168916afe928d67d2ca` | `crates.io:t4a-private-gemm-x86@0.1.34` |
| `oneroute_proto_71` | `936b97546ddc86a56d7e2a9abaff1d3cd891a0d52fab7821f94c645c056cc92f` | `3d69d49ed1af6854e81dfa6a18e42513afb4bb00efe369b77ad08894f716808e` | `4ab55ac3c1166c448cb0a168916afe928d67d2ca` | `6330e804800ab07eaeb61c263599cb8ea14598a7` |

### Slurm jobs (`lab-job -w keyaki`)

Full Slurm accounting is in `jobs.tsv`; sanitized logs are in `logs/`.

- **Job `19058` (`p428-1-j1`, Job 1)**: `cpu` partition, node `keyaki`, `-c 60`, `235000M`, timelimit `01:00:00`, `2027-01-01T16:35:18`–`17:11:11` JST, elapsed `00:35:53`, `COMPLETED`, exit `0:0`. Built `gemm71`, `main_base`, `main_proto`, `main_proto_71`; ran Stage 1 hero `500x2000x250000` at 60/32/16/8T (**116** `tenferro_rows.tsv` rows) and Stage 2 direct `gemm71` suite (**306** `gemm71_rows.tsv` rows).
- **Job `19066` (`p428-1-j2`, Job 2)**: `cpu` partition, node `keyaki`, `-c 60`, `235000M`, timelimit `01:00:00`, `2027-01-01T17:24:39`–`18:25:05` JST, elapsed `01:00:26`, `TIMEOUT`, exit `0:0`. Verified SHA-256 of the 4 prebuilt Job 1 binaries, built `oneroute_proto` and `oneroute_proto_71`, and ran Stage 3 controls (`k=64` vs `k=65`, `BufferPool` cap, control shapes, one-route hero, A/A control), Stage 4 size sweeps (`1..1024 MiB` `add` and `dot_general`), and Stage 5 partial 1T hero (**1,534** additional `tenferro_rows.tsv` rows; Job 1+2 total **1,650** rows).
- **Job `19071` (`p428-2-j3`, Job 3 — `p428.2` follow-on)**: `cpu` partition, node `keyaki`, `-c 60`, `235000M`, timelimit `00:30:00`, `2027-01-01T19:21:45`–`19:27:03` JST, elapsed `00:05:18`, `COMPLETED`, exit `0:0`. Reused and SHA-256-verified all 6 prebuilt Job 1/2 binaries (`0` mismatches) and completed the remaining Stage 5 1T measurements: `gemm71_touched` 1T `500x2000x250000` (**9** rows in `results/gemm71_rows_job3.tsv`) and the 5 missing Round 2 `hero_3517_main` 1T rows (**5** rows in `results/tenferro_rows_job3.tsv`; **14** Job 3 rows total). See §5.

This probe extends the root-cause investigation in `data/probes/p422.1-3517-keyaki/` (PR #746) by evaluating the candidate fixes for [tensor4all/tenferro-rs#3527](https://github.com/tensor4all/tenferro-rs/issues/3527) (PR #3529 on `main`, PR #3530 on `redesign/one-route`) and [tensor4all/t4a-private-gemm-x86#71](https://github.com/tensor4all/t4a-private-gemm-x86/issues/71) individually and in combination.

---

## 2. Host facts & provenance audit

Snapshots captured at job start in `results/host_facts_keyaki-job1.txt` and `results/host_facts_keyaki-job2.txt`:

- **Host**: `keyaki` — AMD EPYC 7702P 64-Core Processor (Zen 2, AVX2+FMA, SMT off, 1 socket, 64 online CPUs `0-63`, 1 NUMA node, 251 GiB RAM, L1d 2 MiB, L2 32 MiB, L3 256 MiB).
- **OS & Kernel**: `Linux keyaki 6.8.0-107-generic #107-Ubuntu SMP PREEMPT_DYNAMIC x86_64`.
- **Allocation & frequency**: Slurm allocation `60` CPUs (`Cpus_allowed_list: 0-59`, `Mems_allowed_list: 0`), `governor=performance`, `boost=0`, `thp_enabled=[madvise]`, `thp_defrag=[madvise]`.
- **Per-row audit**:
  - `results/tenferro_rows.tsv`: **1,650** rows (`116` Job 1 + `1,534` Job 2). Every row recorded `host=keyaki`, `governor=performance`, `boost=0`, `nproc=60`, `cpus_allowed=0-59`, `mhz_med=1994.0..2000.0` (`2000.0 MHz` median), `mhz_min=1549.8..2000.0`, `mhz_max=1999.8..2006.6`.
  - `results/gemm71_rows.tsv`: **306** rows (Job 1). Every row recorded `host=keyaki`, `governor=performance`, `boost=0`, `nproc=60`, `cpus_allowed=0-59`, `mhz_med=1995.4..2000.0`, `mhz_min=1513.5..1999.8`, `mhz_max=2000.0..2007.8`, and `CHECK_FAULTS` failures: **0 / 306**.
- **Output digest verification**: **0 mismatches** across all **18** `tenferro` `(op, shape)` pairs and all **6** `gemm71` shapes (bit-for-bit identical output digests across every arm and thread count).
- **Minor page-fault counter audit**: **94 / 1,650** `tenferro_rows.tsv` rows differ by `±1` page between `/proc/self/stat` `minflt` and `getrusage(RUSAGE_SELF)` `ru_minflt` (`90` rows with `minflt - ru_minflt = +1`, `4` rows with `-1`). This is benign (sequential reads of the two counters bracketing the call) and does not affect any finding.
- **Truncation disclosure (Job 2 `TIMEOUT` at `01:00:26`, exit `0:0`; completed in Job 3 `p428.2`, see §5)**:
  - Stages 1, 2, 3a–3e, and 4 completed **100%** in Jobs 1–2.
  - Only **Stage 5** was truncated in Job 2 and subsequently completed in Job 3 (`19071`):
    - `hero_3517_main` at `1T` (`500x2000x250000`): **16 / 21** planned rows completed in Job 2 (`main_base` `n=3`, `main_now` `n=3`, and `n=2` for the other 5 scheduled arms; `main_both_all` was not scheduled at 1T); Job 3 added the remaining **5** Round 2 rows so all **7** scheduled 1T arms reach `n = 3`.
    - `gemm71_touched` at `1T` (`500x2000x250000`): **0 / 9** planned rows were reached in Job 2; Job 3 completed all **9 / 9** rows.

---

## 3. Key findings

1. **60T hero `500x2000x250000` (953.7 MiB, 244,141 pages) — both fixes eliminate the 19.4× minor page-fault amplification, and `#71 (all)` also removes the secondary wide-GEMM scheduling gap**:
   - On `main` (`16ae10cd`): baseline `main_base` / `main_now` take **5282.54 / 5278.23 ms** (`94.7 GF/s`, `4.74M` faults = `19.40×`). Tenferro parallel first-touch (`main_touched_first`) drops this **9.4×** to **562.15 ms** (`889.4 GF/s`, `244,141` faults = `1.00×`), `main_touch_madvise` reaches **527.74 ms** (`947.4 GF/s`, `1,416` faults), and reused buffer (`main_touched_output`) is **519.93 ms** (`961.7 GF/s`, `0` faults). `#71 alone (first)` reaches **504.73 ms** (`990.6 GF/s`, `1.00×`), and `#71 alone (all)` reaches **363.37 ms** (`1376.0 GF/s`, **14.5×** faster than `main_now` and **1.43×** faster than reused `main_touched_output`). Combining both (`main_both_first` `511.69 ms`, `main_both_all` `369.90 ms`) adds only ~6–7 ms for the separate first-touch pass.
   - On `redesign/one-route` (`4ab55ac3`): results track `main` closely (`or_now` **5269.12 ms** → `or_touched_first` **552.70 ms**, `or_touch_madvise` **512.51 ms**, `or_touched_output` **517.17 ms**, `or_71_first` **498.04 ms**, `or_71_all` **360.94 ms**, `or_both_first` **504.77 ms**, `or_both_all` **369.29 ms**).
2. **`#71` `n = 2000` boundary finding (no strip-splitting at 32T or 60T)**:
   - In `t4a-private-gemm-x86#71` (`6330e804`, `src/lib.rs:claims_strips`), column-strip claiming requires `strips >= 2 * dom_width`, with strip width `nf * nr = 32` columns for AVX2 `f64` (`nr = 4`, `nf = 32 / nr = 8` for both wide and square shapes).
   - For `2000x2000x2000` (`n = 2000`), `strips = ceil(2000 / 32) = 63`. On single-NUMA `keyaki` (`dom_width = threads`), `63 >= 2 * T` holds at `8T` (`16`) and `16T` (`32`), where `#71` activates strip-splitting (`7,814` faults = `1.00×`, `44.89 ms` vs `59.59 ms` at 16T). At **`32T` (`2 * 32 = 64 > 63`)** and **`60T` (`2 * 60 = 120 > 63`)**, `claims_strips` returns `false` and **no strip-splitting occurs**. Consequently, `main_71_first` and `main_71_all` revert to per-job claiming and suffer full page-fault amplification (`58,085` faults = `7.43×`, `69.02 ms` at 32T; `116,738` faults = `14.94×`, `123.45 ms` at 60T — matching `main_now` at `69.20 ms` / `121.47 ms`). By contrast, tenferro-side parallel first-touch (`main_touched_first` and `main_both_first`) holds `7,813` faults (`1.00×`) and achieves **27.07 / 27.28 ms** at 32T and **21.93 / 21.91 ms** at 60T.
   - The same `strips >= 2 * dom_width` cutoff appears in the `dot_general` size sweep at `4 MiB` (`n = 1048`, `33` strips: `#71` active at 8/16T, inactive at 32/60T where `main_71_first` takes `17.68 / 21.23 ms` vs `main_touched_first` `4.71 / 4.11 ms`) and `1 MiB` (`n = 262`, `9` strips: inactive at all multi-thread counts; note `500 * 262 * 8 = 1,048,000 B < 1 MiB` default `TENFERRO_FIRST_TOUCH_MIN_BYTES`, so tenferro-side first-touch is also skipped at `1 MiB`).
3. **Direct `#71` `TOUCHED=1` regression gate (`K = 2000`, `MxKxN`, `<=3%` target)**:
   - Wide shapes (`500x2000x62500`, `500x2000x250000`) speed up strongly (`-16.7%` to `-35.5%` for `strips_all`, `-3.4%` to `-11.4%` for `strips_first`).
   - Square (`2000x2000x2000`) and tall (`62500x2000x500`) show regressions above `+3%` at intermediate thread counts: `2000x2000x2000` at 16T (`+11.46%` `all`, `+8.62%` `first`) and 8T (`+3.52%` `first`), and `62500x2000x500` at 8T (`+29.82%` `all`, `+19.05%` `first`) and 16T (`+3.44%` `all`).
4. **Elementwise `add` size sweep (`1..1024 MiB`)**:
   - Elementwise `add` already partitions output cleanly across threads (`1.00×` faults in `main_add_now`), so adding an explicit parallel `touch` pass (`main_add_touch`) adds memory-bandwidth overhead at `>=16 MiB` (`53.04 ms` → `79.89 ms` at 60T `1024 MiB`), whereas `MADV_HUGEPAGE` alone (`main_add_madvise`) drops faults to `0.01×` (`1,534`) and speeds up `1024 MiB` at 60T to `37.62 ms` (approaching reused `main_add_kept` `32.87 ms`).

---

## 4. Summary tables

Full 640-group harvested tables (Jobs 1–3 combined) are in `table.md` and `table.tsv`; raw rows are in `results/tenferro_rows.tsv`, `results/tenferro_rows_job3.tsv`, `results/gemm71_rows.tsv`, and `results/gemm71_rows_job3.tsv`. Unless noted, cells show `median_ms (median_minflt / faults_per_page)`. Section 4 preserves the Job 1/2 summary tables; see §5 for Job 3 (`p428.2`) and the complete 3-round 1T combined tables.

### 4.1 Hero `500x2000x250000` (953.7 MiB, 244,141 pages) — `main` PR #3529 (`16ae10cd`) + `#71` (`6330e804`)

#### All 60T arms (4 rounds ABBA)

| arm | n | med_ms | iqr_ms | min..max ms | GF/s | med_minflt | flt/page |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `main_base` | 4 | 5282.54 | 9.88 | 5271.11..5290.74 | 94.7 | 4,737,014 | 19.40 |
| `main_now` | 4 | 5278.23 | 24.81 | 5260.13..5298.33 | 94.7 | 4,736,700 | 19.40 |
| `main_71_base` | 4 | 5269.79 | 10.18 | 5261.22..5276.10 | 94.9 | 4,737,803 | 19.41 |
| `main_touched_first` | 4 | 562.15 | 4.36 | 554.23..562.55 | 889.4 | 244,141 | 1.00 |
| `main_madvise` | 4 | 615.60 | 3.53 | 611.46..617.12 | 812.2 | 46,880 | 0.19 |
| `main_touch_madvise` | 4 | 527.74 | 2.89 | 524.36..528.92 | 947.4 | 1,416 | 0.01 |
| `main_touched_output` | 4 | 519.93 | 3.04 | 516.58..520.93 | 961.7 | 0 | 0.00 |
| `main_71_first` | 4 | 504.73 | 3.77 | 502.24..506.71 | 990.6 | 244,142 | 1.00 |
| `main_71_all` | 4 | 363.37 | 1.39 | 361.09..363.69 | 1376.0 | 244,144 | 1.00 |
| `main_both_first` | 4 | 511.69 | 2.63 | 510.94..514.86 | 977.1 | 244,141 | 1.00 |
| `main_both_all` | 4 | 369.90 | 0.94 | 369.15..370.33 | 1351.7 | 244,141 | 1.00 |

#### Thread scaling `1 / 8 / 16 / 32 / 60T` (`main`)

| threads | BEFORE (base) | now (off) | touched first | touched output (kept) | #71 alone (first) | #71 alone (all) | both (first) | both (all) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1\* | 19351.17 (244,889 / 1.00x) | 19332.85 (244,890 / 1.00x) | 19334.24 (244,891 / 1.00x) | 19345.54 (244,892 / 1.00x) | 19358.01 (244,890 / 1.00x) | 19373.53 (244,892 / 1.00x) | 19378.70 (244,892 / 1.00x) | — |
| 8 | 3111.65 (1,151,072 / 4.71x) | 3101.68 (1,147,793 / 4.70x) | 2646.24 (244,141 / 1.00x) | 2573.48 (0 / 0.00x) | 2562.22 (244,169 / 1.00x) | 2237.92 (244,174 / 1.00x) | 2570.25 (244,141 / 1.00x) | 2236.93 (244,141 / 1.00x) |
| 16 | 3818.16 (3,318,440 / 13.59x) | 3816.75 (3,322,593 / 13.61x) | 1461.48 (244,141 / 1.00x) | 1407.99 (0 / 0.00x) | 1417.42 (244,150 / 1.00x) | 1143.24 (244,152 / 1.00x) | 1401.83 (244,141 / 1.00x) | 1127.03 (244,141 / 1.00x) |
| 32 | 4186.09 (3,742,758 / 15.33x) | 4124.13 (3,743,416 / 15.33x) | 848.08 (244,141 / 1.00x) | 803.57 (0 / 0.00x) | 799.28 (244,147 / 1.00x) | 594.76 (244,147 / 1.00x) | 812.02 (244,141 / 1.00x) | 596.81 (244,141 / 1.00x) |
| 60 | 5282.54 (4,737,014 / 19.40x) | 5278.23 (4,736,700 / 19.40x) | 562.15 (244,141 / 1.00x) | 519.93 (0 / 0.00x) | 504.73 (244,142 / 1.00x) | 363.37 (244,144 / 1.00x) | 511.69 (244,141 / 1.00x) | 369.90 (244,141 / 1.00x) |

*\*1T is from truncated Stage 5 (16/21 rows; see §4.9). Because Stage 5 ran with `warmup=0`, `main_touched_output` incurred the initial 1.00× page faults on its single timed call.*

### 4.2 Hero `500x2000x250000` — `redesign/one-route` PR #3530 (`4ab55ac3`) + `#71` (`6330e804`)

#### All 60T arms (4 rounds ABBA)

| arm | n | med_ms | iqr_ms | min..max ms | GF/s | med_minflt | flt/page |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `or_now` | 4 | 5269.12 | 75.45 | 5201.02..5326.02 | 94.9 | 4,735,753 | 19.40 |
| `or_touched_first` | 4 | 552.70 | 6.48 | 542.94..555.63 | 904.6 | 244,141 | 1.00 |
| `or_madvise` | 4 | 605.89 | 6.91 | 596.65..608.49 | 825.2 | 46,856 | 0.19 |
| `or_touch_madvise` | 4 | 512.51 | 4.11 | 505.55..513.16 | 975.6 | 1,416 | 0.01 |
| `or_touched_output` | 4 | 517.17 | 2.82 | 515.60..519.12 | 966.8 | 0 | 0.00 |
| `or_71_first` | 4 | 498.04 | 3.66 | 496.63..502.92 | 1003.9 | 244,144 | 1.00 |
| `or_71_all` | 4 | 360.94 | 0.86 | 360.50..362.13 | 1385.3 | 244,144 | 1.00 |
| `or_both_first` | 4 | 504.77 | 2.89 | 502.50..506.10 | 990.5 | 244,141 | 1.00 |
| `or_both_all` | 4 | 369.29 | 1.59 | 368.48..371.27 | 1353.9 | 244,141 | 1.00 |

#### Thread scaling `8 / 16 / 32 / 60T` (`one-route`)

| threads | now (off) | touched first | touched output (kept) | #71 alone (first) | #71 alone (all) | both (first) | both (all) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 3118.48 (1,152,863 / 4.72x) | 2630.23 (244,141 / 1.00x) | 2571.42 (0 / 0.00x) | 2558.75 (244,166 / 1.00x) | 2233.42 (244,191 / 1.00x) | 2568.30 (244,141 / 1.00x) | 2236.65 (244,141 / 1.00x) |
| 16 | 3967.98 (3,359,609 / 13.76x) | 1465.15 (244,141 / 1.00x) | 1419.15 (0 / 0.00x) | 1421.89 (244,153 / 1.00x) | 1139.01 (244,154 / 1.00x) | 1406.19 (244,141 / 1.00x) | 1124.39 (244,141 / 1.00x) |
| 32 | 4278.58 (3,752,027 / 15.37x) | 856.60 (244,141 / 1.00x) | 815.30 (0 / 0.00x) | 803.18 (244,145 / 1.00x) | 593.39 (244,146 / 1.00x) | 809.80 (244,141 / 1.00x) | 597.66 (244,141 / 1.00x) |
| 60 | 5269.12 (4,735,753 / 19.40x) | 552.70 (244,141 / 1.00x) | 517.17 (0 / 0.00x) | 498.04 (244,144 / 1.00x) | 360.94 (244,144 / 1.00x) | 504.77 (244,141 / 1.00x) | 369.29 (244,141 / 1.00x) |

### 4.3 Direct `t4a-private-gemm-x86#71` suite (`6330e804`)

#### Fresh `500xKx250000` (`K = 64, 65, 2000`)

| K | threads | baseline | strips_all | strips_first | populate | touched |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 8 | 193.25 (244,614 / 1.00x) | 194.29 (244,607 / 1.00x) | 193.07 (244,610 / 1.00x) | 421.75 (244,593 / 1.00x) | 90.50 (451 / 0.00x) |
| 64 | 60 | 68.93 (244,592 / 1.00x) | 72.15 (244,594 / 1.00x) | 69.28 (244,593 / 1.00x) | 377.45 (244,593 / 1.00x) | 25.24 (451 / 0.00x) |
| 65 | 8 | 1704.73 (1,743,923 / 7.14x) | 192.63 (244,607 / 1.00x) | 196.44 (244,606 / 1.00x) | 510.62 (244,596 / 1.00x) | 149.40 (454 / 0.00x) |
| 65 | 16 | 3689.48 (3,739,476 / 15.32x) | 126.54 (244,605 / 1.00x) | 126.82 (244,604 / 1.00x) | 445.90 (244,596 / 1.00x) | 91.41 (454 / 0.00x) |
| 65 | 32 | 3702.10 (3,859,865 / 15.81x) | 90.49 (244,594 / 1.00x) | 91.71 (244,594 / 1.00x) | 432.83 (244,597 / 1.00x) | 62.05 (456 / 0.00x) |
| 65 | 60 | 4617.28 (4,744,245 / 19.43x) | 70.16 (244,594 / 1.00x) | 71.69 (244,593 / 1.00x) | 406.56 (244,602 / 1.00x) | 53.68 (458 / 0.00x) |
| 2000 | 16 | 4542.28 (3,433,457 / 14.06x) | 1164.34 (245,023 / 1.00x) | 1396.14 (245,023 / 1.00x) | 1717.39 (245,017 / 1.00x) | 1392.29 (878 / 0.00x) |
| 2000 | 32 | 4313.58 (3,747,578 / 15.35x) | 613.33 (245,019 / 1.00x) | 774.80 (245,021 / 1.00x) | 1117.36 (245,019 / 1.00x) | 786.61 (876 / 0.00x) |
| 2000 | 60 | 5159.36 (4,701,527 / 19.26x) | 381.94 (245,018 / 1.00x) | 523.48 (245,019 / 1.00x) | 871.52 (245,020 / 1.00x) | 546.66 (882 / 0.00x) |

#### Touched (`TOUCHED=1`) regression gate (`K = 2000`, `<=3%` target)

| shape (`MxKxN`) | threads | baseline ms | `strips_all` ms (delta%) | `strips_first` ms (delta%) |
| --- | ---: | ---: | ---: | ---: |
| `2000x2000x2000` | 1 | 618.34 | 620.54 (+0.36%) | 620.47 (+0.34%) |
| `2000x2000x2000` | 8 | 90.31 | 91.77 (+1.62%) | 93.49 (+3.52%) |
| `2000x2000x2000` | 16 | 49.65 | 55.34 (+11.46%) | 53.93 (+8.62%) |
| `2000x2000x2000` | 32 | 30.68 | 31.15 (+1.53%) | 31.34 (+2.15%) |
| `2000x2000x2000` | 60 | 38.09 | 34.54 (-9.32%) | 39.06 (+2.55%) |
| `62500x2000x500` | 1 | 4776.14 | 4775.22 (-0.02%) | 4781.94 (+0.12%) |
| `62500x2000x500` | 8 | 803.11 | 1042.58 (+29.82%) | 956.13 (+19.05%) |
| `62500x2000x500` | 16 | 441.60 | 456.77 (+3.44%) | 445.37 (+0.85%) |
| `62500x2000x500` | 32 | 353.41 | 359.15 (+1.62%) | 355.18 (+0.50%) |
| `62500x2000x500` | 60 | 422.70 | 422.26 (-0.10%) | 424.63 (+0.46%) |
| `500x2000x62500` | 1 | 4808.75 | 4783.25 (-0.53%) | 4773.62 (-0.73%) |
| `500x2000x62500` | 8 | 657.93 | 548.07 (-16.70%) | 635.92 (-3.35%) |
| `500x2000x62500` | 16 | 350.52 | 279.56 (-20.24%) | 337.80 (-3.63%) |
| `500x2000x62500` | 32 | 204.39 | 147.29 (-27.94%) | 195.18 (-4.51%) |
| `500x2000x62500` | 60 | 159.92 | 109.78 (-31.35%) | 141.62 (-11.44%) |
| `500x2000x250000` | 8 | 2631.42 | 2173.12 (-17.42%) | 2536.19 (-3.62%) |
| `500x2000x250000` | 16 | 1396.57 | 1099.08 (-21.30%) | 1334.41 (-4.45%) |
| `500x2000x250000` | 32 | 793.87 | 566.48 (-28.64%) | 743.08 (-6.40%) |
| `500x2000x250000` | 60 | 537.32 | 346.68 (-35.48%) | 484.07 (-9.91%) |

*(Note: All shapes in this report use `MxKxN` order to match `results/*.tsv` and `table.md`; the wide hero shape `500x2000x250000` is `M = 500, K = 2000, N = 250000` (`500x250000x2000` in `gemm71` `MxNxK` stdout), `244,141` output pages, digest `500f28d988441524`. Its 1T touched run was scheduled in Stage 5 and not reached before the Job 2 timeout; Job 3 completed all 9/9 rows — see §5.2.)*

### 4.4 `k = 64` vs `k = 65` boundary pair in `tenferro-rs` (`500xKx250000`)

| shape | threads | `main_now` | `main_touched_first` | `main_touched_output` | `main_71_first` | `main_71_all` | `main_both_first` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `500x64x250000` | 8 | 170.93 (244,170 / 1.00x) | 160.14 (244,141 / 1.00x) | 91.46 (0 / 0.00x) | 172.19 (244,168 / 1.00x) | 171.96 (244,167 / 1.00x) | 160.12 (244,141 / 1.00x) |
| `500x64x250000` | 60 | 58.01 (244,141 / 1.00x) | 66.77 (244,141 / 1.00x) | 16.44 (0 / 0.00x) | 58.07 (244,141 / 1.00x) | 58.17 (244,142 / 1.00x) | 64.52 (244,141 / 1.00x) |
| `500x65x250000` | 8 | 1264.10 (1,709,974 / 7.00x) | 213.64 (244,141 / 1.00x) | 145.63 (0 / 0.00x) | 171.03 (244,168 / 1.00x) | 172.26 (244,164 / 1.00x) | 162.14 (244,141 / 1.00x) |
| `500x65x250000` | 60 | 4718.94 (4,764,108 / 19.51x) | 94.97 (244,141 / 1.00x) | 47.05 (0 / 0.00x) | 58.20 (244,141 / 1.00x) | 58.14 (244,142 / 1.00x) | 61.46 (244,141 / 1.00x) |

### 4.5 `BufferPool` cap control (`100 MiB` default vs `2 GiB`, `500x2000x250000` at 60T)

| arm | n | med_ms | iqr_ms | GF/s | med_minflt | flt/page |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `main_pool100m_off` | 4 | 5281.92 | 19.01 | 94.7 | 4,737,270 | 19.40 |
| `main_pool2g_off` | 4 | 518.24 | 8.49 | 964.8 | 0 | 0.00 |
| `main_pool100m_touch` | 4 | 557.63 | 5.74 | 896.7 | 244,141 | 1.00 |
| `main_pool2g_touch` | 4 | 513.17 | 6.21 | 974.4 | 0 | 0.00 |
| `main_71_pool100m_off` | 4 | 504.90 | 3.98 | 990.3 | 244,144 | 1.00 |
| `main_71_pool2g_off` | 4 | 469.17 | 4.51 | 1065.7 | 0 | 0.00 |

### 4.6 Control shapes (`2000x2000x2000`, `500x2000x4096`, `500x2000x62500`)

| shape | threads | `main_now` | `main_touched_first` | `main_touched_output` | `main_71_first` | `main_71_all` | `main_both_first` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2000x2000x2000` | 1 | 644.82 (10,017 / 1.28x) | 641.37 (10,015 / 1.28x) | 643.45 (10,016 / 1.28x) | 642.11 (10,015 / 1.28x) | 644.33 (10,018 / 1.28x) | 641.79 (10,019 / 1.28x) |
| `2000x2000x2000` | 8 | 87.50 (17,891 / 2.29x) | 83.66 (7,813 / 1.00x) | 79.61 (0 / 0.00x) | 83.71 (7,814 / 1.00x) | 86.67 (7,813 / 1.00x) | 83.51 (7,813 / 1.00x) |
| `2000x2000x2000` | 16 | 59.59 (31,896 / 4.08x) | 45.54 (7,813 / 1.00x) | 42.18 (0 / 0.00x) | 44.89 (7,814 / 1.00x) | 48.97 (7,814 / 1.00x) | 45.41 (7,813 / 1.00x) |
| `2000x2000x2000` | 32 | 69.20 (58,281 / 7.46x) | 27.07 (7,813 / 1.00x) | 24.85 (0 / 0.00x) | 69.02 (58,085 / 7.43x) | 68.61 (58,159 / 7.44x) | 27.28 (7,813 / 1.00x) |
| `2000x2000x2000` | 60 | 121.47 (116,306 / 14.89x) | 21.93 (7,813 / 1.00x) | 19.60 (0 / 0.00x) | 123.45 (116,738 / 14.94x) | 122.55 (116,922 / 14.96x) | 21.91 (7,813 / 1.00x) |
| `500x2000x4096` | 1 | 327.73 (4,001 / 1.00x) | 325.30 (4,001 / 1.00x) | 327.45 (4,000 / 1.00x) | 326.48 (4,001 / 1.00x) | 326.49 (4,001 / 1.00x) | 326.86 (4,001 / 1.00x) |
| `500x2000x4096` | 8 | 52.73 (19,692 / 4.92x) | 44.56 (4,001 / 1.00x) | 43.27 (0 / 0.00x) | 43.91 (4,002 / 1.00x) | 41.04 (4,002 / 1.00x) | 44.14 (4,001 / 1.00x) |
| `500x2000x4096` | 16 | 58.66 (53,261 / 13.31x) | 25.26 (4,001 / 1.00x) | 24.24 (0 / 0.00x) | 24.90 (4,002 / 1.00x) | 22.64 (4,002 / 1.00x) | 24.70 (4,001 / 1.00x) |
| `500x2000x4096` | 32 | 61.42 (61,088 / 15.27x) | 15.42 (4,001 / 1.00x) | 14.41 (0 / 0.00x) | 14.90 (4,002 / 1.00x) | 13.55 (4,002 / 1.00x) | 15.17 (4,001 / 1.00x) |
| `500x2000x4096` | 60 | 73.96 (77,475 / 19.37x) | 10.91 (4,001 / 1.00x) | 9.96 (0 / 0.00x) | 10.94 (4,002 / 1.00x) | 11.43 (4,001 / 1.00x) | 11.35 (4,001 / 1.00x) |
| `500x2000x62500` | 8 | 787.04 (295,331 / 4.84x) | 662.25 (61,036 / 1.00x) | 643.44 (0 / 0.00x) | 642.99 (61,039 / 1.00x) | 564.51 (61,040 / 1.00x) | 646.09 (61,036 / 1.00x) |
| `500x2000x62500` | 16 | 964.69 (831,386 / 13.62x) | 370.41 (61,036 / 1.00x) | 354.19 (0 / 0.00x) | 359.04 (61,040 / 1.00x) | 289.61 (61,038 / 1.00x) | 354.37 (61,036 / 1.00x) |
| `500x2000x62500` | 32 | 1049.02 (939,365 / 15.39x) | 217.86 (61,036 / 1.00x) | 204.31 (0 / 0.00x) | 203.32 (61,037 / 1.00x) | 151.36 (61,037 / 1.00x) | 203.39 (61,036 / 1.00x) |
| `500x2000x62500` | 60 | 1290.40 (1,185,540 / 19.42x) | 147.24 (61,036 / 1.00x) | 132.42 (0 / 0.00x) | 130.44 (61,036 / 1.00x) | 91.49 (61,036 / 1.00x) | 132.85 (61,036 / 1.00x) |

### 4.7 A/A control (same binary `bench_main_proto` twice)

| shape | threads | `fresh_1` ms | `fresh_2` ms (delta%) | `kept_1` ms | `kept_2` ms (delta%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `500x2000x62500` | 1 | 4891.60 | 4897.45 (+0.12%) | 4889.23 | 4894.25 (+0.10%) |
| `500x2000x62500` | 8 | 660.26 | 660.25 (-0.00%) | 641.65 | 642.68 (+0.16%) |
| `500x2000x62500` | 16 | 368.20 | 368.20 (-0.00%) | 354.24 | 353.95 (-0.08%) |
| `500x2000x62500` | 32 | 217.27 | 217.96 (+0.32%) | 203.30 | 204.99 (+0.83%) |
| `500x2000x62500` | 60 | 142.57 | 142.33 (-0.17%) | 129.80 | 131.64 (+1.42%) |
| `500x2000x250000` | 8 | 2629.90 | 2634.15 (+0.16%) | 2574.47 | 2575.66 (+0.05%) |
| `500x2000x250000` | 16 | 1459.33 | 1455.86 (-0.24%) | 1411.00 | 1409.43 (-0.11%) |
| `500x2000x250000` | 32 | 853.72 | 852.29 (-0.17%) | 811.29 | 822.86 (+1.43%) |
| `500x2000x250000` | 60 | 560.00 | 559.38 (-0.11%) | 520.76 | 518.47 (-0.44%) |

### 4.8 Output size sweeps (`1..1024 MiB`) — elementwise `add` and `dot_general`

#### Elementwise `add`

| threads | size | `main_add_now` | `main_add_touch` | `main_add_madvise` | `main_add_touch_madvise` | `main_add_kept` |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 1MiB | 0.44 (259 / 1.01x) | 0.44 (259 / 1.01x) | 0.44 (259 / 1.01x) | 0.43 (259 / 1.01x) | 0.07 (3 / 0.01x) |
| 1 | 4MiB | 1.89 (1,024 / 1.00x) | 1.89 (1,024 / 1.00x) | 1.84 (1,024 / 1.00x) | 1.90 (1,024 / 1.00x) | 0.34 (0 / 0.00x) |
| 1 | 16MiB | 8.84 (4,096 / 1.00x) | 8.81 (4,096 / 1.00x) | 4.55 (1,030 / 0.25x) | 4.56 (1,030 / 0.25x) | 2.34 (0 / 0.00x) |
| 1 | 64MiB | 35.84 (16,384 / 1.00x) | 35.55 (16,384 / 1.00x) | 14.34 (1,054 / 0.06x) | 14.37 (1,054 / 0.06x) | 9.35 (0 / 0.00x) |
| 1 | 256MiB | 141.81 (65,536 / 1.00x) | 141.76 (65,536 / 1.00x) | 59.67 (1,150 / 0.02x) | 59.93 (1,150 / 0.02x) | 42.27 (0 / 0.00x) |
| 1 | 1024MiB | 551.46 (262,144 / 1.00x) | 541.52 (262,144 / 1.00x) | 233.87 (1,534 / 0.01x) | 235.12 (1,534 / 0.01x) | 167.86 (0 / 0.00x) |
| 8 | 1MiB | 0.22 (256 / 1.00x) | 0.23 (256 / 1.00x) | 0.24 (256 / 1.00x) | 0.24 (256 / 1.00x) | 0.05 (0 / 0.00x) |
| 8 | 4MiB | 0.40 (1,024 / 1.00x) | 0.44 (1,024 / 1.00x) | 0.44 (1,024 / 1.00x) | 0.51 (1,024 / 1.00x) | 0.18 (0 / 0.00x) |
| 8 | 16MiB | 1.99 (4,096 / 1.00x) | 2.87 (4,096 / 1.00x) | 2.70 (1,034 / 0.25x) | 2.70 (1,030 / 0.25x) | 1.60 (0 / 0.00x) |
| 8 | 64MiB | 7.45 (16,384 / 1.00x) | 11.88 (16,384 / 1.00x) | 8.22 (1,054 / 0.06x) | 10.22 (1,054 / 0.06x) | 6.50 (0 / 0.00x) |
| 8 | 256MiB | 28.10 (65,536 / 1.00x) | 44.31 (65,536 / 1.00x) | 29.02 (1,150 / 0.02x) | 39.31 (1,150 / 0.02x) | 25.55 (0 / 0.00x) |
| 8 | 1024MiB | 108.76 (262,144 / 1.00x) | 172.30 (262,144 / 1.00x) | 112.32 (1,534 / 0.01x) | 155.00 (1,534 / 0.01x) | 102.35 (0 / 0.00x) |
| 16 | 1MiB | 0.27 (256 / 1.00x) | 0.26 (256 / 1.00x) | 0.26 (256 / 1.00x) | 0.26 (256 / 1.00x) | 0.05 (0 / 0.00x) |
| 16 | 4MiB | 0.39 (1,024 / 1.00x) | 0.45 (1,024 / 1.00x) | 0.40 (1,024 / 1.00x) | 0.45 (1,024 / 1.00x) | 0.09 (0 / 0.00x) |
| 16 | 16MiB | 0.98 (4,096 / 1.00x) | 1.23 (4,096 / 1.00x) | 1.20 (1,040 / 0.25x) | 1.21 (1,036 / 0.25x) | 0.31 (0 / 0.00x) |
| 16 | 64MiB | 4.39 (16,384 / 1.00x) | 7.50 (16,384 / 1.00x) | 5.22 (1,054 / 0.06x) | 5.71 (1,054 / 0.06x) | 3.78 (0 / 0.00x) |
| 16 | 256MiB | 16.79 (65,536 / 1.00x) | 27.18 (65,536 / 1.00x) | 16.97 (1,150 / 0.02x) | 22.08 (1,150 / 0.02x) | 14.23 (0 / 0.00x) |
| 16 | 1024MiB | 62.72 (262,144 / 1.00x) | 102.77 (262,144 / 1.00x) | 63.84 (1,534 / 0.01x) | 86.56 (1,534 / 0.01x) | 56.70 (0 / 0.00x) |
| 32 | 1MiB | 0.26 (256 / 1.00x) | 0.26 (256 / 1.00x) | 0.25 (256 / 1.00x) | 0.25 (256 / 1.00x) | 0.05 (0 / 0.00x) |
| 32 | 4MiB | 0.45 (1,024 / 1.00x) | 0.47 (1,024 / 1.00x) | 0.44 (1,024 / 1.00x) | 0.47 (1,024 / 1.00x) | 0.06 (0 / 0.00x) |
| 32 | 16MiB | 0.86 (4,096 / 1.00x) | 0.98 (4,096 / 1.00x) | 0.62 (1,050 / 0.26x) | 0.60 (1,048 / 0.26x) | 0.18 (0 / 0.00x) |
| 32 | 64MiB | 3.47 (16,384 / 1.00x) | 5.26 (16,384 / 1.00x) | 3.95 (1,072 / 0.07x) | 3.50 (1,054 / 0.06x) | 2.37 (0 / 0.00x) |
| 32 | 256MiB | 11.70 (65,536 / 1.00x) | 20.53 (65,536 / 1.00x) | 11.29 (1,150 / 0.02x) | 14.16 (1,150 / 0.02x) | 9.10 (0 / 0.00x) |
| 32 | 1024MiB | 46.79 (262,144 / 1.00x) | 81.78 (262,144 / 1.00x) | 41.23 (1,534 / 0.01x) | 54.81 (1,534 / 0.01x) | 36.13 (0 / 0.00x) |
| 60 | 1MiB | 0.26 (256 / 1.00x) | 0.25 (256 / 1.00x) | 0.26 (256 / 1.00x) | 0.25 (256 / 1.00x) | 0.04 (0 / 0.00x) |
| 60 | 4MiB | 0.49 (1,024 / 1.00x) | 0.54 (1,024 / 1.00x) | 0.48 (1,024 / 1.00x) | 0.56 (1,024 / 1.00x) | 0.07 (0 / 0.00x) |
| 60 | 16MiB | 1.00 (4,096 / 1.00x) | 1.04 (4,096 / 1.00x) | 0.58 (1,071 / 0.26x) | 0.85 (1,070 / 0.26x) | 0.13 (0 / 0.00x) |
| 60 | 64MiB | 3.49 (16,384 / 1.00x) | 4.20 (16,384 / 1.00x) | 2.90 (1,095 / 0.07x) | 3.16 (1,095 / 0.07x) | 0.72 (0 / 0.00x) |
| 60 | 256MiB | 13.65 (65,536 / 1.00x) | 20.56 (65,536 / 1.00x) | 10.71 (1,150 / 0.02x) | 11.53 (1,150 / 0.02x) | 8.27 (0 / 0.00x) |
| 60 | 1024MiB | 53.04 (262,144 / 1.00x) | 79.89 (262,144 / 1.00x) | 37.62 (1,534 / 0.01x) | 48.48 (1,534 / 0.01x) | 32.87 (0 / 0.00x) |

#### `dot_general` (`1..1024 MiB`)

| threads | size | `main_now` | `main_touched_first` | `main_madvise` | `main_touch_madvise` | `main_touched_output` | `main_71_first` | `main_71_all` | `main_both_first` |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1MiB | 24.25 (946 / 3.69x) | 24.31 (946 / 3.69x) | — | — | 24.14 (942 / 3.68x) | 24.16 (942 / 3.68x) | — | 24.29 (941 / 3.68x) |
| 1 | 4MiB | 81.72 (1,639 / 1.60x) | 81.81 (1,639 / 1.60x) | — | — | 81.62 (1,638 / 1.60x) | 81.76 (1,639 / 1.60x) | — | 81.74 (1,639 / 1.60x) |
| 1 | 16MiB | 331.36 (4,618 / 1.13x) | 330.51 (4,618 / 1.13x) | — | — | 330.30 (4,618 / 1.13x) | 330.63 (4,618 / 1.13x) | — | 330.85 (4,618 / 1.13x) |
| 1 | 64MiB | 1317.67 (17,067 / 1.04x) | 1313.39 (17,067 / 1.04x) | — | — | 1315.30 (17,066 / 1.04x) | 1319.67 (17,067 / 1.04x) | — | 1316.21 (17,067 / 1.04x) |
| 1 | 256MiB | 5242.79 (66,130 / 1.01x) | 5237.28 (66,130 / 1.01x) | — | — | 5242.06 (66,129 / 1.01x) | 5249.85 (66,130 / 1.01x) | — | 5242.97 (66,130 / 1.01x) |
| 8 | 1MiB | 3.62 (875 / 3.42x) | 3.60 (824 / 3.22x) | — | — | 3.28 (0 / 0.00x) | 3.69 (813 / 3.18x) | — | 3.62 (839 / 3.28x) |
| 8 | 4MiB | 13.67 (4,823 / 4.71x) | 11.76 (1,024 / 1.00x) | — | — | 11.22 (0 / 0.00x) | 12.45 (1,025 / 1.00x) | — | 12.49 (1,024 / 1.00x) |
| 8 | 16MiB | 52.83 (19,583 / 4.78x) | 45.30 (4,096 / 1.00x) | — | — | 43.95 (0 / 0.00x) | 45.03 (4,097 / 1.00x) | — | 44.92 (4,096 / 1.00x) |
| 8 | 64MiB | 211.80 (77,725 / 4.74x) | 178.21 (16,384 / 1.00x) | — | — | 172.80 (0 / 0.00x) | 174.02 (16,386 / 1.00x) | — | 174.41 (16,384 / 1.00x) |
| 8 | 256MiB | 840.19 (310,188 / 4.73x) | 707.24 (65,536 / 1.00x) | — | — | 689.42 (0 / 0.00x) | 692.58 (65,544 / 1.00x) | — | 692.26 (65,536 / 1.00x) |
| 8 | 1024MiB | 3334.91 (1,233,871 / 4.71x) | 2831.70 (262,144 / 1.00x) | — | — | 2756.66 (0 / 0.00x) | 2759.00 (262,171 / 1.00x) | — | 2759.91 (262,144 / 1.00x) |
| 16 | 1MiB | 4.31 (3,230 / 12.62x) | 4.38 (3,230 / 12.62x) | — | — | 2.17 (0 / 0.00x) | 4.28 (3,195 / 12.48x) | — | 4.40 (3,230 / 12.62x) |
| 16 | 4MiB | 15.59 (13,534 / 13.22x) | 6.58 (1,024 / 1.00x) | — | — | 6.36 (0 / 0.00x) | 7.69 (1,025 / 1.00x) | — | 7.62 (1,024 / 1.00x) |
| 16 | 16MiB | 58.80 (54,142 / 13.22x) | 25.65 (4,096 / 1.00x) | — | — | 24.64 (0 / 0.00x) | 25.77 (4,097 / 1.00x) | — | 25.52 (4,096 / 1.00x) |
| 16 | 64MiB | 252.18 (221,918 / 13.54x) | 100.13 (16,384 / 1.00x) | — | — | 95.62 (0 / 0.00x) | 97.36 (16,386 / 1.00x) | — | 96.45 (16,384 / 1.00x) |
| 16 | 256MiB | 1029.56 (891,463 / 13.60x) | 396.89 (65,536 / 1.00x) | — | — | 380.13 (0 / 0.00x) | 385.11 (65,541 / 1.00x) | — | 381.66 (65,536 / 1.00x) |
| 16 | 1024MiB | 4203.81 (3,583,718 / 13.67x) | 1577.16 (262,144 / 1.00x) | — | — | 1522.33 (0 / 0.00x) | 1525.12 (262,157 / 1.00x) | — | 1512.77 (262,144 / 1.00x) |
| 32 | 1MiB | 4.28 (3,946 / 15.41x) | 4.39 (3,948 / 15.42x) | — | — | 0.99 (0 / 0.00x) | 4.39 (3,947 / 15.42x) | — | 4.43 (3,919 / 15.31x) |
| 32 | 4MiB | 17.48 (15,790 / 15.42x) | 4.71 (1,024 / 1.00x) | — | — | 4.30 (0 / 0.00x) | 17.68 (15,771 / 15.40x) | — | 4.67 (1,024 / 1.00x) |
| 32 | 16MiB | 61.88 (62,404 / 15.23x) | 15.68 (4,097 / 1.00x) | — | — | 14.71 (0 / 0.00x) | 15.80 (4,097 / 1.00x) | — | 15.57 (4,097 / 1.00x) |
| 32 | 64MiB | 265.40 (251,616 / 15.36x) | 58.85 (16,384 / 1.00x) | — | — | 55.70 (0 / 0.00x) | 56.84 (16,384 / 1.00x) | — | 56.24 (16,384 / 1.00x) |
| 32 | 256MiB | 1123.18 (1,008,189 / 15.38x) | 232.83 (65,536 / 1.00x) | — | — | 219.99 (0 / 0.00x) | 239.39 (87,692 / 1.34x) | — | 219.25 (65,536 / 1.00x) |
| 32 | 1024MiB | 4552.53 (4,021,071 / 15.34x) | 917.48 (262,144 / 1.00x) | — | — | 871.60 (0 / 0.00x) | 868.46 (262,153 / 1.00x) | — | 864.12 (262,144 / 1.00x) |
| 60 | 1MiB | 5.39 (5,021 / 19.61x) | 5.40 (5,029 / 19.64x) | 5.37 (5,019 / 19.61x) | 5.47 (5,022 / 19.62x) | 0.76 (0 / 0.00x) | 5.44 (5,031 / 19.65x) | 5.33 (5,011 / 19.57x) | 5.42 (5,019 / 19.61x) |
| 60 | 4MiB | 21.20 (19,844 / 19.38x) | 4.11 (1,024 / 1.00x) | 21.23 (19,881 / 19.41x) | 4.11 (1,024 / 1.00x) | 3.43 (0 / 0.00x) | 21.23 (19,921 / 19.45x) | 20.97 (19,878 / 19.41x) | 4.08 (1,024 / 1.00x) |
| 60 | 16MiB | 75.95 (79,612 / 19.44x) | 11.17 (4,096 / 1.00x) | 29.42 (20,403 / 4.98x) | 11.65 (1,069 / 0.26x) | 9.96 (0 / 0.00x) | 11.18 (4,096 / 1.00x) | 10.96 (4,096 / 1.00x) | 11.28 (4,096 / 1.00x) |
| 60 | 64MiB | 324.06 (318,325 / 19.43x) | 40.55 (16,384 / 1.00x) | 60.24 (21,850 / 1.33x) | 38.42 (1,087 / 0.07x) | 36.52 (0 / 0.00x) | 37.07 (16,385 / 1.00x) | 29.34 (16,384 / 1.00x) | 37.61 (16,384 / 1.00x) |
| 60 | 256MiB | 1371.51 (1,273,619 / 19.43x) | 156.51 (65,536 / 1.00x) | 179.18 (27,493 / 0.42x) | 142.21 (1,150 / 0.02x) | 140.77 (0 / 0.00x) | 165.47 (93,793 / 1.43x) | 125.69 (93,727 / 1.43x) | 141.38 (65,536 / 1.00x) |
| 60 | 1024MiB | 5680.89 (5,086,002 / 19.40x) | 603.39 (262,144 / 1.00x) | 663.04 (50,389 / 0.19x) | 563.32 (1,534 / 0.01x) | 557.97 (0 / 0.00x) | 545.17 (262,147 / 1.00x) | 393.60 (262,148 / 1.00x) | 550.59 (262,144 / 1.00x) |

### 4.9 Stage 5 partial `1T` hero (`500x2000x250000`, 16 / 21 rows completed before Job 2 timeout)

| arm | n | med_ms | spread_ms | min..max ms | GF/s | med_minflt | flt/page |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `main_base` | 3 | 19351.17 | 42.86 | 19351.13..19393.99 | 25.8 | 244,889 | 1.00 |
| `main_now` | 3 | 19332.85 | 33.00 | 19323.88..19356.88 | 25.9 | 244,890 | 1.00 |
| `main_touched_first` | 2 | 19334.24 | 24.50 | 19321.99..19346.49 | 25.9 | 244,891 | 1.00 |
| `main_touched_output` | 2 | 19345.54 | 14.76 | 19338.16..19352.92 | 25.9 | 244,892 | 1.00 |
| `main_71_first` | 2 | 19358.01 | 1.50 | 19357.26..19358.76 | 25.8 | 244,890 | 1.00 |
| `main_71_all` | 2 | 19373.53 | 44.74 | 19351.16..19395.90 | 25.8 | 244,892 | 1.00 |
| `main_both_first` | 2 | 19378.70 | 14.18 | 19371.61..19385.80 | 25.8 | 244,892 | 1.00 |

*(All 7 scheduled arms completed `n >= 2` in Job 2; Job 3 completed the 5 missing Round 2 rows and all 9/9 `gemm71_touched` 1T rows — see §5.)*

---

## 5. Job 3 (`p428.2` — Stage 5 1T completion)

Job 3 (`p428.2`, follow-on to PR #747) completed the Stage 5 1T measurements truncated by the Job 2 timeout, reusing the exact same six prebuilt `keyaki` release binaries and the same four 40-hex source revisions from §1:

- `tensor4all/tenferro-rs` `main` before (`main_base`): `fe8ea54f856cb3fc66ad4168a4fc90422310e2fa`
- `tensor4all/tenferro-rs` `main` PR #3529 (`main_proto`): `16ae10cd63ebf643d893cce5940b55f263aa1d8b`
- `tensor4all/tenferro-rs` `redesign/one-route` PR #3530 (`oneroute_proto`): `4ab55ac3c1166c448cb0a168916afe928d67d2ca` (with `tensor4all/strided-rs` patched at `05e1942ea5cf83d552a81499f5bfec75841e7a39`)
- `tensor4all/t4a-private-gemm-x86` #71 (`gemm71`): `6330e804800ab07eaeb61c263599cb8ea14598a7`

### 5.1 Slurm accounting & provenance audit

- **Slurm job**: `19071` (`p428-2-j3`), `cpu` partition, node `keyaki`, `-c 60`, `235000M`, timelimit `00:30:00`, `2027-01-01T19:21:45`–`19:27:03` JST (elapsed `00:05:18`), `COMPLETED`, exit `0:0`.
- **Host & frequency**: `Cpus_allowed_list: 0-59`, `Mems_allowed_list: 0`, `boost=0`, `governor=performance`, `nproc=60`, `mhz_med=2000.0` across all 14 rows (`mhz_min=1771.3..2000.0`, `mhz_max=2000.0`). Host snapshot in `results/host_facts_keyaki-job3.txt`; sanitized log in `logs/lab-job-19071.log`.
- **Binary verification**: All 6 prebuilt `keyaki` binaries from Job 1/2 were SHA-256 verified at Job 3 start with **0 mismatches** (`results/binaries_sha256.tsv` is identical to Job 1/2; per-row `bin_sha` mismatches: **0 / 14**).
- **Row counts**: **14 rows = expected 14**:
  - `results/gemm71_rows_job3.tsv`: **9** rows (30-column schema identical to `results/gemm71_rows.tsv`, `check_faults_ok=pass` on **9 / 9** rows, `mhz_med=2000.0`, `mhz_min=1771.3..1995.3`, `mhz_max=2000.0`).
  - `results/tenferro_rows_job3.tsv`: **5** rows (36-column schema identical to `results/tenferro_rows.tsv`, `mhz_med=2000.0`, `mhz_min=1799.2..2000.0`, `mhz_max=2000.0`).
- **Digest verification**:
  - `gemm71_rows_job3.tsv` (`500x2000x250000`): `500f28d988441524` across all 9 rows — matches Job 1/2.
  - `tenferro_rows_job3.tsv` (`500x2000x250000`): `c2f60821b74822bf` across all 5 rows — matches Job 1/2.
- **Expected counter & warmup details (same as Job 2)**:
  - **`minflt − ru_minflt = +1`** on all 5 `hero_3517_main` 1T rows: in `scripts/bench_main.rs`, `proc_self_minflt()` reads `/proc/self/stat` before `ru_minflt()` calls `getrusage(RUSAGE_SELF)` on `warmup=0` runs, causing a benign `+1`-page offset between the two sequential counter reads.
  - **`main_touched_output` records `1.003` faults/page (`244,892` faults) at 1T**: Stage 5 runs with `warmup=0`, leaving the `calloc`-backed `kept` output buffer untouched until `rep=0`.

### 5.2 `gemm71_touched` 1T `500x2000x250000` (`MxKxN`, 3 rounds in alternating order × 3 arms = 9 rows)

| arm | n | med_ms | iqr_ms | min..max ms | delta vs baseline | GF/s | med_faults | flt/page | digest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `baseline` | 3 | 18889.87 | 70.77 | 18874.22..18944.99 | +0.00% | 26.47 | 514 | 0.002 | `500f28d988441524` |
| `strips_all` | 3 | 18897.60 | 19.56 | 18881.37..18900.93 | +0.04% | 26.46 | 514 | 0.002 | `500f28d988441524` |
| `strips_first` | 3 | 18884.84 | 45.93 | 18870.48..18916.41 | -0.03% | 26.48 | 514 | 0.002 | `500f28d988441524` |

*(Wide shape `M = 500, K = 2000, N = 250000`, `244,141` output pages — same case and digest as the `8/16/32/60T` rows in §4.3 — run in `fwd`/`rev`/`fwd` alternating order. Raw faults span `514–515`, `0.002` faults/page across all 9 rows. Both strip modes stay flat at 1T within `+0.04% / -0.03%`, well inside the `<= 3%` touched regression gate.)*

### 5.3 `hero_3517_main` 1T Round 2 missing 5 rows (`500x2000x250000`)

| arm | round | order | elapsed_ms | GF/s | minflt | ru_minflt | flt/page | mhz_med | digest |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `main_touched_first` | 2 | fwd | 19326.607 | 25.87 | 244,891 | 244,890 | 1.003 | 2000.0 | `c2f60821b74822bf` |
| `main_touched_output` | 2 | fwd | 19349.081 | 25.84 | 244,892 | 244,891 | 1.003 | 2000.0 | `c2f60821b74822bf` |
| `main_71_first` | 2 | fwd | 19349.547 | 25.84 | 244,890 | 244,889 | 1.003 | 2000.0 | `c2f60821b74822bf` |
| `main_71_all` | 2 | fwd | 19383.117 | 25.80 | 244,890 | 244,889 | 1.003 | 2000.0 | `c2f60821b74822bf` |
| `main_both_first` | 2 | fwd | 19398.419 | 25.78 | 244,890 | 244,889 | 1.003 | 2000.0 | `c2f60821b74822bf` |

### 5.4 Combined `hero_3517_main` 1T `500x2000x250000` (Job 2 + Job 3, 3 rounds each)

*(`main_base` and `main_now` already completed Round 2 in Job 2; Job 3 supplied Round 2 for the remaining five arms.)*

| arm | n | med_ms | min..max ms | GF/s | med_minflt | flt/page |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `main_base` | 3 | 19351.17 | 19351.13..19393.99 | 25.84 | 244,889 | 1.003 |
| `main_now` | 3 | 19332.85 | 19323.88..19356.88 | 25.86 | 244,890 | 1.003 |
| `main_touched_first` | 3 | 19326.61 | 19321.99..19346.49 | 25.87 | 244,891 | 1.003 |
| `main_touched_output` | 3 | 19349.08 | 19338.16..19352.92 | 25.84 | 244,892 | 1.003 |
| `main_71_first` | 3 | 19357.26 | 19349.55..19358.76 | 25.83 | 244,890 | 1.003 |
| `main_71_all` | 3 | 19383.12 | 19351.16..19395.90 | 25.80 | 244,890 | 1.003 |
| `main_both_first` | 3 | 19385.80 | 19371.61..19398.42 | 25.79 | 244,890 | 1.003 |

---

## 6. Files in this directory

- `README.md` — this report (Jobs 1–2 `p428.1` + Job 3 `p428.2`).
- `jobs.tsv` — Slurm accounting table for Jobs `19058`, `19066`, and `19071`.
- `manifest.json` — exact revisions and variant configuration.
- `table.md`, `table.tsv` — complete 640-group harvested summary tables from Jobs 1–3 (`results/tenferro_rows.tsv` + `results/tenferro_rows_job3.tsv` and `results/gemm71_rows.tsv` + `results/gemm71_rows_job3.tsv`).
- `results/` — raw `tenferro_rows.tsv` (1,650 rows, Jobs 1–2), `tenferro_rows_job3.tsv` (5 rows, Job 3), `gemm71_rows.tsv` (306 rows, Job 1), `gemm71_rows_job3.tsv` (9 rows, Job 3), `binaries_sha256.tsv` (6 builds, reused and verified in Job 3), `host_facts_keyaki-job1.txt`, `host_facts_keyaki-job2.txt`, and `host_facts_keyaki-job3.txt`.
- `locks/` — exact `Cargo.<build_label>.lock` snapshots for all 6 builds.
- `logs/` — sanitized Slurm logs (`lab-job-19058.log`, `lab-job-19066.log`, `lab-job-19071.log`).
- `scripts/` — `harvest.py`, `harvest_job3.py`, `run_matrix.py`, `run_job1.sh`, `run_job2.sh`, `run_job3.sh`, `bench_main.rs`, `bench_oneroute.rs`, and harness `Cargo.*.toml` manifests. No binaries are included.
