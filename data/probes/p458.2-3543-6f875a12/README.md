# p458.2 — tenferro-rs #3543, f32 short-row softmax

## Revisions (full 40-hex)

- **Before (base):** `5f16a7ee9913f59de7d4c6b5062efa757d99ab3d` (`chore: bump strided-* pins to 0.19.7`)
- **After (candidate, PR #3543):** `6f875a12d665002e032d37874df69f89a21619d7` (`perf(cpu): move f32 short-row softmax forwards to strided_nn::row`)
- **Built binaries (SHA-256, recorded per row in `cells/*.csv`):**
  - `bin/before`: `7cf3f33171dd8af8b8fea43f0ebc6c32531a9f1c7c0337226bc9c320d2187c18`
  - `bin/after`: `f1b7abf04ede76adeb3eaa70053ca8caa3252379845daadc1d10cf613daf2350`

The PR body uses the older `992106a62` baseline for its minisforum numbers; the review comment requests the matched Strided 0.19.7 comparison above. The direct tree diff changes only softmax source, tests and design docs. The later PR head changes only tests/docs relative to the measured head.

## Scope and method

39 comparisons per thread count (21 short + 18 large = 39; 117 total across 1/4/8 threads): `log_softmax`, `masked_softmax`, `masked_log_softmax`; `16x16` and `1024x1024` on column-major contiguous axis 0 and strided axis 1 (`eager_forward`, `traced_forward`, and `traced_forward_backward`). `8x4096` axis 0 is `eager_forward` only. Short jobs precede large jobs at 1/4/8T; these are targeted comparisons, not a general suite or a publication campaign.

The build replaces the upstream `softmax_row` bench source with the same local driver (`softmax_row.rs`) in both exact checkouts (`RUSTFLAGS='-C target-cpu=native'`). Inputs, pool, eager session entry, trace compilation and runtime preparation are untimed. Compiled trace times the `Runtime::run` boundary, including intrinsic per-run dispatch. Outputs live to the end of each batch, then are dropped untimed. Each fresh launch has 3 warmups and 15 batches (128 operations per batch for `16x16`, 4 otherwise); five before/after rounds alternate `BA AB BA AB BA` (10 launches per cell, 60 measurement launches total), with median-of-launch-medians per arm. Gate threshold: no row may exceed `1.03` (`after/before`); this is not an A/A-characterized confirmation campaign.

## Host and provenance

- **Host:** `EVO-X2`, `nproc=16`, exclusive Slurm `perf` allocation (`#SBATCH -p perf --exclusive -c 16`).
- **L3 domain placement:** Measured CPUs in the first L3 domain (`0` for 1T, `0,1,2,3` for 4T, `0,1,2,3,4,5,6,7` for 8T); Python observer pinned to the second L3 domain (`8,9,10,11,12,13,14,15`).
- **Power state (checked before and after all 60 launches / 17,550 raw rows):** `boost=0`, `governor=performance`, `cap_khz=3000000` (3.0 GHz), unchanged across every launch.
- **Idle gate:** Per-CPU idleness checked across the measured L3 domain (2 s window, <=5% busy per CPU, no competing build/bench process on the domain) before every launch.

Per-cell launch metadata and `scaling_cur_freq` MHz readings across the 10 launches per cell (unique launch-CPU readings: 260 total pre-launch and 260 total post-launch):

| cell | job | measured CPUs | observer CPUs | launches | raw rows | `mhz_before` med [min–max] (2000 MHz count) | `mhz_after` med [min–max] (2000 MHz count) | `mhz_after` med (before / after arm) |
|---|---:|---|---|---:|---:|---|---|---|
| `short-t1` | 11226 | `0` | `8,9,10,11,12,13,14,15` | 10 | 3150 | 2000.0 [2000.0–2992.8] (6/10) | 2981.3 [2979.2–2982.2] (0/10) | 2981.1 / 2981.7 |
| `short-t4` | 11227 | `0,1,2,3` | `8,9,10,11,12,13,14,15` | 10 | 3150 | 2000.0 [2000.0–2994.5] (30/40) | 2958.5 [2945.7–2983.0] (0/40) | 2975.6 / 2949.5 |
| `short-t8` | 11228 | `0,1,2,3,4,5,6,7` | `8,9,10,11,12,13,14,15` | 10 | 3150 | 2000.0 [2000.0–2993.7] (77/80) | 2961.8 [2000.0–2982.3] (1/80) | 2961.8 / 2961.9 |
| `large-t1` | 11229 | `0` | `8,9,10,11,12,13,14,15` | 10 | 2700 | 2000.0 [2000.0–2992.8] (6/10) | 2987.4 [2985.1–2988.6] (0/10) | 2986.6 / 2987.4 |
| `large-t4` | 11230 | `0,1,2,3` | `8,9,10,11,12,13,14,15` | 10 | 2700 | 2000.0 [2000.0–2991.6] (39/40) | 2995.2 [2981.4–3001.2] (0/40) | 2995.0 / 2996.7 |
| `large-t8` | 11231 | `0,1,2,3,4,5,6,7` | `8,9,10,11,12,13,14,15` | 10 | 2700 | 2000.0 [2000.0–2990.4] (73/80) | 2999.7 [2983.8–3007.3] (0/80) | 2998.3 / 3000.8 |

**MHz provenance note:** Because `cell.py` samples `mhz_before` immediately after the 2 s idle gate, idle CPUs frequently report the `2000.0` MHz floor (231/260 pre-launch CPU readings; range `2000.0–2994.5` MHz). Immediately post-launch (`mhz_after`), 259/260 CPU readings are at full non-boost active clock (`2938.1–3007.3` MHz, overall median `2982.4` MHz); the single `2000.0` MHz post-launch reading occurs in `short-t8` round 2 `before` on CPU 1 while the other 7 measured CPUs in that launch read `2956.5–2982.3` MHz. Every row in a cell shares that cell's 10 launches, so per-row MHz values in the tables below come directly from the enclosing cell's `mhz_after` metadata.

## Jobs

All 8 jobs ran on `EVO-X2` (`NumCPUs=16`, partition `perf`, `--exclusive`) on 2027-01-02 JST and finished `COMPLETED` with exit code `0:0`:

| job id | name | dependency | limit | nice | state | exit | runtime | start–end (JST) |
|---:|---|---|---|---:|---|---|---:|---|
| 11224 | `p458.2-build` | `-` | 00:30:00 | 13000 | COMPLETED | `0:0` | 00:11:38 | 18:19:33–18:31:11 |
| 11225 | `p458.2-dry` | `afterok:11224` | 00:10:00 | 11000 | COMPLETED | `0:0` | 00:00:05 | 18:31:11–18:31:16 |
| 11226 | `p458.2-short-t1` | `afterok:11224:11225` | 00:15:00 | 11500 | COMPLETED | `0:0` | 00:00:24 | 18:31:16–18:31:40 |
| 11227 | `p458.2-short-t4` | `afterok:11224:11225,afterany:11226` | 00:15:00 | 11500 | COMPLETED | `0:0` | 00:00:22 | 18:31:41–18:32:03 |
| 11228 | `p458.2-short-t8` | `afterok:11224:11225,afterany:11227` | 00:15:00 | 11500 | COMPLETED | `0:0` | 00:00:23 | 18:32:03–18:32:26 |
| 11229 | `p458.2-large-t1` | `afterok:11224:11225,afterany:11228` | 00:15:00 | 11500 | COMPLETED | `0:0` | 00:00:35 | 18:32:26–18:33:01 |
| 11230 | `p458.2-large-t4` | `afterok:11224:11225,afterany:11229` | 00:15:00 | 11500 | COMPLETED | `0:0` | 00:00:28 | 18:33:01–18:33:29 |
| 11231 | `p458.2-large-t8` | `afterok:11224:11225,afterany:11230` | 00:15:00 | 11500 | COMPLETED | `0:0` | 00:00:26 | 18:33:30–18:33:56 |

## Dry run

**PASS** (job `11225`, `p458.2-dry`, `COMPLETED`, exit `0:0`, `00:00:05`). Verified one 1T `after` launch for `short` and one for `large` on `measured=0`, `observer=8,9,10,11,12,13,14,15` under the same class A idle and power gates. The dry-run CSVs (`rehearsal/short-t1.csv`, 22 lines = header + 21 rows; `rehearsal/large-t1.csv`, 19 lines = header + 18 rows; 41 lines total) are untracked run outputs excluded by `.gitignore`; `logs/dry-11225.log` is the retained evidence recording these line counts.

## Harvest and row counts

- **Raw rows:** **17,550** total across 6 cell files (`short-t{1,4,8}.csv`: 3,150 rows each = 21 ops × 15 samples × 10 launches; `large-t{1,4,8}.csv`: 2,700 rows each = 18 ops × 15 samples × 10 launches).
- **Local harvest verification:** Re-running `python3 harvest.py` locally against the copied `cells/` exits `0` with `117 comparisons; 0 exceed 3% slowdown` and reproduces `summary.csv` byte-for-byte.
- **Summary:** **0 / 117** comparisons exceed `1.03` (max `after/before` = `1.0202`); **109 / 117** are `<= 1.00`; **8 / 117** are in `(1.00, 1.0202]`.

## Rows > 1.00 (8 / 117, all <= 1.0202)

| T | shape | axis | op | mode | before (ns) | after (ns) | after/before | `mhz_after` med [min–max] |
|---:|---|---:|---|---|---:|---:|---:|---|
| 1 | `8x4096` | 0 | `masked_softmax` | `eager_forward` | 84884.8 | 86597.2 | 1.0202 | 2981.3 [2979.2–2982.2] |
| 1 | `1024x1024` | 1 | `log_softmax` | `traced_forward_backward` | 1660114.5 | 1692638.5 | 1.0196 | 2987.4 [2985.1–2988.6] |
| 1 | `1024x1024` | 1 | `masked_softmax` | `eager_forward` | 569336.0 | 574270.8 | 1.0087 | 2987.4 [2985.1–2988.6] |
| 8 | `16x16` | 0 | `masked_softmax` | `traced_forward_backward` | 7744.3 | 7797.8 | 1.0069 | 2961.8 [2000.0–2982.3] |
| 1 | `1024x1024` | 1 | `log_softmax` | `traced_forward` | 585955.5 | 588315.5 | 1.0040 | 2987.4 [2985.1–2988.6] |
| 1 | `1024x1024` | 1 | `masked_softmax` | `traced_forward` | 605217.2 | 607387.2 | 1.0036 | 2987.4 [2985.1–2988.6] |
| 8 | `16x16` | 0 | `masked_log_softmax` | `traced_forward_backward` | 8196.9 | 8221.4 | 1.0030 | 2961.8 [2000.0–2982.3] |
| 1 | `1024x1024` | 1 | `masked_softmax` | `traced_forward_backward` | 1648797.5 | 1649710.0 | 1.0006 | 2987.4 [2985.1–2988.6] |

## Results by thread count

Values are medians of the 5 per-launch sample medians in nanoseconds (`before_ns`, `after_ns` from `summary.csv`); `after/before < 1.0` means `after` (`6f875a12`) is faster. Per-row MHz reports the enclosing cell's `mhz_after` median and `[min–max]` across its 10 launches.

### 1 thread (`short-t1` + `large-t1`)

| shape | axis | op | mode | before (ns) | after (ns) | after/before | `mhz_after` med [min–max] |
|---|---:|---|---|---:|---:|---:|---|
| `16x16` | 0 | `log_softmax` | `eager_forward` | 1700.3 | 1509.8 | 0.8880 | 2981.3 [2979.2–2982.2] |
| `16x16` | 0 | `log_softmax` | `traced_forward` | 2464.7 | 2259.3 | 0.9167 | 2981.3 [2979.2–2982.2] |
| `16x16` | 0 | `log_softmax` | `traced_forward_backward` | 6685.7 | 6299.0 | 0.9422 | 2981.3 [2979.2–2982.2] |
| `16x16` | 0 | `masked_log_softmax` | `eager_forward` | 2345.5 | 2277.4 | 0.9710 | 2981.3 [2979.2–2982.2] |
| `16x16` | 0 | `masked_log_softmax` | `traced_forward` | 3596.8 | 3550.2 | 0.9871 | 2981.3 [2979.2–2982.2] |
| `16x16` | 0 | `masked_log_softmax` | `traced_forward_backward` | 8161.1 | 8000.4 | 0.9803 | 2981.3 [2979.2–2982.2] |
| `16x16` | 0 | `masked_softmax` | `eager_forward` | 2272.7 | 2210.7 | 0.9727 | 2981.3 [2979.2–2982.2] |
| `16x16` | 0 | `masked_softmax` | `traced_forward` | 3502.4 | 3429.6 | 0.9792 | 2981.3 [2979.2–2982.2] |
| `16x16` | 0 | `masked_softmax` | `traced_forward_backward` | 7801.5 | 7683.0 | 0.9848 | 2981.3 [2979.2–2982.2] |
| `16x16` | 1 | `log_softmax` | `eager_forward` | 2551.0 | 2188.7 | 0.8580 | 2981.3 [2979.2–2982.2] |
| `16x16` | 1 | `log_softmax` | `traced_forward` | 3423.8 | 2991.6 | 0.8738 | 2981.3 [2979.2–2982.2] |
| `16x16` | 1 | `log_softmax` | `traced_forward_backward` | 7911.8 | 7300.5 | 0.9227 | 2981.3 [2979.2–2982.2] |
| `16x16` | 1 | `masked_log_softmax` | `eager_forward` | 2900.4 | 2551.9 | 0.8799 | 2981.3 [2979.2–2982.2] |
| `16x16` | 1 | `masked_log_softmax` | `traced_forward` | 4171.0 | 3760.8 | 0.9017 | 2981.3 [2979.2–2982.2] |
| `16x16` | 1 | `masked_log_softmax` | `traced_forward_backward` | 9444.1 | 8791.3 | 0.9309 | 2981.3 [2979.2–2982.2] |
| `16x16` | 1 | `masked_softmax` | `eager_forward` | 2694.3 | 2488.0 | 0.9235 | 2981.3 [2979.2–2982.2] |
| `16x16` | 1 | `masked_softmax` | `traced_forward` | 3957.6 | 3728.0 | 0.9420 | 2981.3 [2979.2–2982.2] |
| `16x16` | 1 | `masked_softmax` | `traced_forward_backward` | 8731.5 | 8326.8 | 0.9536 | 2981.3 [2979.2–2982.2] |
| `8x4096` | 0 | `log_softmax` | `eager_forward` | 89432.0 | 60373.0 | 0.6751 | 2981.3 [2979.2–2982.2] |
| `8x4096` | 0 | `masked_log_softmax` | `eager_forward` | 99574.0 | 90557.0 | 0.9094 | 2981.3 [2979.2–2982.2] |
| `8x4096` | 0 | `masked_softmax` | `eager_forward` | 84884.8 | 86597.2 | 1.0202 | 2981.3 [2979.2–2982.2] |
| `1024x1024` | 0 | `log_softmax` | `eager_forward` | 530107.2 | 516400.2 | 0.9741 | 2987.4 [2985.1–2988.6] |
| `1024x1024` | 0 | `log_softmax` | `traced_forward` | 530824.8 | 520697.5 | 0.9809 | 2987.4 [2985.1–2988.6] |
| `1024x1024` | 0 | `log_softmax` | `traced_forward_backward` | 1560445.5 | 1553150.8 | 0.9953 | 2987.4 [2985.1–2988.6] |
| `1024x1024` | 0 | `masked_log_softmax` | `eager_forward` | 635083.8 | 542487.0 | 0.8542 | 2987.4 [2985.1–2988.6] |
| `1024x1024` | 0 | `masked_log_softmax` | `traced_forward` | 621169.5 | 533279.8 | 0.8585 | 2987.4 [2985.1–2988.6] |
| `1024x1024` | 0 | `masked_log_softmax` | `traced_forward_backward` | 1980016.5 | 1819224.5 | 0.9188 | 2987.4 [2985.1–2988.6] |
| `1024x1024` | 0 | `masked_softmax` | `eager_forward` | 629664.0 | 543626.8 | 0.8634 | 2987.4 [2985.1–2988.6] |
| `1024x1024` | 0 | `masked_softmax` | `traced_forward` | 615787.0 | 537897.2 | 0.8735 | 2987.4 [2985.1–2988.6] |
| `1024x1024` | 0 | `masked_softmax` | `traced_forward_backward` | 1587349.8 | 1435807.0 | 0.9045 | 2987.4 [2985.1–2988.6] |
| `1024x1024` | 1 | `log_softmax` | `eager_forward` | 569746.0 | 565306.2 | 0.9922 | 2987.4 [2985.1–2988.6] |
| `1024x1024` | 1 | `log_softmax` | `traced_forward` | 585955.5 | 588315.5 | 1.0040 | 2987.4 [2985.1–2988.6] |
| `1024x1024` | 1 | `log_softmax` | `traced_forward_backward` | 1660114.5 | 1692638.5 | 1.0196 | 2987.4 [2985.1–2988.6] |
| `1024x1024` | 1 | `masked_log_softmax` | `eager_forward` | 621219.2 | 591118.0 | 0.9515 | 2987.4 [2985.1–2988.6] |
| `1024x1024` | 1 | `masked_log_softmax` | `traced_forward` | 654160.8 | 620269.5 | 0.9482 | 2987.4 [2985.1–2988.6] |
| `1024x1024` | 1 | `masked_log_softmax` | `traced_forward_backward` | 1940560.2 | 1867155.2 | 0.9622 | 2987.4 [2985.1–2988.6] |
| `1024x1024` | 1 | `masked_softmax` | `eager_forward` | 569336.0 | 574270.8 | 1.0087 | 2987.4 [2985.1–2988.6] |
| `1024x1024` | 1 | `masked_softmax` | `traced_forward` | 605217.2 | 607387.2 | 1.0036 | 2987.4 [2985.1–2988.6] |
| `1024x1024` | 1 | `masked_softmax` | `traced_forward_backward` | 1648797.5 | 1649710.0 | 1.0006 | 2987.4 [2985.1–2988.6] |

### 4 threads (`short-t4` + `large-t4`)

| shape | axis | op | mode | before (ns) | after (ns) | after/before | `mhz_after` med [min–max] |
|---|---:|---|---|---:|---:|---:|---|
| `16x16` | 0 | `log_softmax` | `eager_forward` | 1739.0 | 1544.5 | 0.8881 | 2958.5 [2945.7–2983.0] |
| `16x16` | 0 | `log_softmax` | `traced_forward` | 2502.6 | 2288.0 | 0.9143 | 2958.5 [2945.7–2983.0] |
| `16x16` | 0 | `log_softmax` | `traced_forward_backward` | 6770.0 | 6325.4 | 0.9343 | 2958.5 [2945.7–2983.0] |
| `16x16` | 0 | `masked_log_softmax` | `eager_forward` | 2349.3 | 2318.9 | 0.9871 | 2958.5 [2945.7–2983.0] |
| `16x16` | 0 | `masked_log_softmax` | `traced_forward` | 3593.2 | 3500.5 | 0.9742 | 2958.5 [2945.7–2983.0] |
| `16x16` | 0 | `masked_log_softmax` | `traced_forward_backward` | 8236.0 | 8171.8 | 0.9922 | 2958.5 [2945.7–2983.0] |
| `16x16` | 0 | `masked_softmax` | `eager_forward` | 2301.6 | 2263.5 | 0.9835 | 2958.5 [2945.7–2983.0] |
| `16x16` | 0 | `masked_softmax` | `traced_forward` | 3514.1 | 3456.3 | 0.9836 | 2958.5 [2945.7–2983.0] |
| `16x16` | 0 | `masked_softmax` | `traced_forward_backward` | 7876.5 | 7804.3 | 0.9908 | 2958.5 [2945.7–2983.0] |
| `16x16` | 1 | `log_softmax` | `eager_forward` | 2616.5 | 2230.2 | 0.8524 | 2958.5 [2945.7–2983.0] |
| `16x16` | 1 | `log_softmax` | `traced_forward` | 3413.0 | 3017.7 | 0.8842 | 2958.5 [2945.7–2983.0] |
| `16x16` | 1 | `log_softmax` | `traced_forward_backward` | 8082.4 | 7371.5 | 0.9121 | 2958.5 [2945.7–2983.0] |
| `16x16` | 1 | `masked_log_softmax` | `eager_forward` | 2982.9 | 2627.4 | 0.8808 | 2958.5 [2945.7–2983.0] |
| `16x16` | 1 | `masked_log_softmax` | `traced_forward` | 4175.6 | 3783.2 | 0.9060 | 2958.5 [2945.7–2983.0] |
| `16x16` | 1 | `masked_log_softmax` | `traced_forward_backward` | 9516.7 | 8905.6 | 0.9358 | 2958.5 [2945.7–2983.0] |
| `16x16` | 1 | `masked_softmax` | `eager_forward` | 2758.6 | 2535.2 | 0.9190 | 2958.5 [2945.7–2983.0] |
| `16x16` | 1 | `masked_softmax` | `traced_forward` | 4017.1 | 3745.3 | 0.9323 | 2958.5 [2945.7–2983.0] |
| `16x16` | 1 | `masked_softmax` | `traced_forward_backward` | 8822.4 | 8490.7 | 0.9624 | 2958.5 [2945.7–2983.0] |
| `8x4096` | 0 | `log_softmax` | `eager_forward` | 43541.2 | 20271.8 | 0.4656 | 2958.5 [2945.7–2983.0] |
| `8x4096` | 0 | `masked_log_softmax` | `eager_forward` | 46603.5 | 31134.0 | 0.6681 | 2958.5 [2945.7–2983.0] |
| `8x4096` | 0 | `masked_softmax` | `eager_forward` | 43073.5 | 30266.5 | 0.7027 | 2958.5 [2945.7–2983.0] |
| `1024x1024` | 0 | `log_softmax` | `eager_forward` | 164299.5 | 138502.8 | 0.8430 | 2995.2 [2981.4–3001.2] |
| `1024x1024` | 0 | `log_softmax` | `traced_forward` | 165259.5 | 138565.5 | 0.8385 | 2995.2 [2981.4–3001.2] |
| `1024x1024` | 0 | `log_softmax` | `traced_forward_backward` | 463424.5 | 415028.8 | 0.8956 | 2995.2 [2981.4–3001.2] |
| `1024x1024` | 0 | `masked_log_softmax` | `eager_forward` | 188783.8 | 149747.5 | 0.7932 | 2995.2 [2981.4–3001.2] |
| `1024x1024` | 0 | `masked_log_softmax` | `traced_forward` | 190756.0 | 150960.0 | 0.7914 | 2995.2 [2981.4–3001.2] |
| `1024x1024` | 0 | `masked_log_softmax` | `traced_forward_backward` | 567081.2 | 491746.0 | 0.8672 | 2995.2 [2981.4–3001.2] |
| `1024x1024` | 0 | `masked_softmax` | `eager_forward` | 194131.0 | 152017.2 | 0.7831 | 2995.2 [2981.4–3001.2] |
| `1024x1024` | 0 | `masked_softmax` | `traced_forward` | 196283.2 | 154502.2 | 0.7871 | 2995.2 [2981.4–3001.2] |
| `1024x1024` | 0 | `masked_softmax` | `traced_forward_backward` | 506228.0 | 418606.0 | 0.8269 | 2995.2 [2981.4–3001.2] |
| `1024x1024` | 1 | `log_softmax` | `eager_forward` | 270593.5 | 231254.8 | 0.8546 | 2995.2 [2981.4–3001.2] |
| `1024x1024` | 1 | `log_softmax` | `traced_forward` | 273708.5 | 227612.5 | 0.8316 | 2995.2 [2981.4–3001.2] |
| `1024x1024` | 1 | `log_softmax` | `traced_forward_backward` | 822660.0 | 754469.8 | 0.9171 | 2995.2 [2981.4–3001.2] |
| `1024x1024` | 1 | `masked_log_softmax` | `eager_forward` | 284625.5 | 245636.8 | 0.8630 | 2995.2 [2981.4–3001.2] |
| `1024x1024` | 1 | `masked_log_softmax` | `traced_forward` | 285475.5 | 243389.2 | 0.8526 | 2995.2 [2981.4–3001.2] |
| `1024x1024` | 1 | `masked_log_softmax` | `traced_forward_backward` | 888745.2 | 821642.8 | 0.9245 | 2995.2 [2981.4–3001.2] |
| `1024x1024` | 1 | `masked_softmax` | `eager_forward` | 251509.0 | 247561.8 | 0.9843 | 2995.2 [2981.4–3001.2] |
| `1024x1024` | 1 | `masked_softmax` | `traced_forward` | 259066.5 | 244661.8 | 0.9444 | 2995.2 [2981.4–3001.2] |
| `1024x1024` | 1 | `masked_softmax` | `traced_forward_backward` | 777694.0 | 749647.2 | 0.9639 | 2995.2 [2981.4–3001.2] |

### 8 threads (`short-t8` + `large-t8`)

| shape | axis | op | mode | before (ns) | after (ns) | after/before | `mhz_after` med [min–max] |
|---|---:|---|---|---:|---:|---:|---|
| `16x16` | 0 | `log_softmax` | `eager_forward` | 1726.2 | 1562.2 | 0.9050 | 2961.8 [2000.0–2982.3] |
| `16x16` | 0 | `log_softmax` | `traced_forward` | 2507.9 | 2301.2 | 0.9176 | 2961.8 [2000.0–2982.3] |
| `16x16` | 0 | `log_softmax` | `traced_forward_backward` | 6659.5 | 6418.1 | 0.9637 | 2961.8 [2000.0–2982.3] |
| `16x16` | 0 | `masked_log_softmax` | `eager_forward` | 2389.5 | 2347.7 | 0.9825 | 2961.8 [2000.0–2982.3] |
| `16x16` | 0 | `masked_log_softmax` | `traced_forward` | 3611.0 | 3552.1 | 0.9837 | 2961.8 [2000.0–2982.3] |
| `16x16` | 0 | `masked_log_softmax` | `traced_forward_backward` | 8196.9 | 8221.4 | 1.0030 | 2961.8 [2000.0–2982.3] |
| `16x16` | 0 | `masked_softmax` | `eager_forward` | 2308.4 | 2266.3 | 0.9818 | 2961.8 [2000.0–2982.3] |
| `16x16` | 0 | `masked_softmax` | `traced_forward` | 3503.6 | 3470.7 | 0.9906 | 2961.8 [2000.0–2982.3] |
| `16x16` | 0 | `masked_softmax` | `traced_forward_backward` | 7744.3 | 7797.8 | 1.0069 | 2961.8 [2000.0–2982.3] |
| `16x16` | 1 | `log_softmax` | `eager_forward` | 2585.2 | 2236.3 | 0.8650 | 2961.8 [2000.0–2982.3] |
| `16x16` | 1 | `log_softmax` | `traced_forward` | 3421.1 | 3035.4 | 0.8873 | 2961.8 [2000.0–2982.3] |
| `16x16` | 1 | `log_softmax` | `traced_forward_backward` | 7963.0 | 7451.4 | 0.9357 | 2961.8 [2000.0–2982.3] |
| `16x16` | 1 | `masked_log_softmax` | `eager_forward` | 2949.8 | 2634.6 | 0.8931 | 2961.8 [2000.0–2982.3] |
| `16x16` | 1 | `masked_log_softmax` | `traced_forward` | 4147.4 | 3857.3 | 0.9300 | 2961.8 [2000.0–2982.3] |
| `16x16` | 1 | `masked_log_softmax` | `traced_forward_backward` | 9399.5 | 8984.6 | 0.9559 | 2961.8 [2000.0–2982.3] |
| `16x16` | 1 | `masked_softmax` | `eager_forward` | 2766.2 | 2569.5 | 0.9289 | 2961.8 [2000.0–2982.3] |
| `16x16` | 1 | `masked_softmax` | `traced_forward` | 4026.1 | 3777.6 | 0.9383 | 2961.8 [2000.0–2982.3] |
| `16x16` | 1 | `masked_softmax` | `traced_forward_backward` | 8778.5 | 8604.3 | 0.9802 | 2961.8 [2000.0–2982.3] |
| `8x4096` | 0 | `log_softmax` | `eager_forward` | 43756.0 | 20334.2 | 0.4647 | 2961.8 [2000.0–2982.3] |
| `8x4096` | 0 | `masked_log_softmax` | `eager_forward` | 46596.0 | 31214.0 | 0.6699 | 2961.8 [2000.0–2982.3] |
| `8x4096` | 0 | `masked_softmax` | `eager_forward` | 43231.0 | 30356.5 | 0.7022 | 2961.8 [2000.0–2982.3] |
| `1024x1024` | 0 | `log_softmax` | `eager_forward` | 112811.2 | 75005.0 | 0.6649 | 2999.7 [2983.8–3007.3] |
| `1024x1024` | 0 | `log_softmax` | `traced_forward` | 113441.2 | 75035.0 | 0.6614 | 2999.7 [2983.8–3007.3] |
| `1024x1024` | 0 | `log_softmax` | `traced_forward_backward` | 311637.0 | 240057.0 | 0.7703 | 2999.7 [2983.8–3007.3] |
| `1024x1024` | 0 | `masked_log_softmax` | `eager_forward` | 123398.5 | 86372.2 | 0.6999 | 2999.7 [2983.8–3007.3] |
| `1024x1024` | 0 | `masked_log_softmax` | `traced_forward` | 127395.8 | 86072.0 | 0.6756 | 2999.7 [2983.8–3007.3] |
| `1024x1024` | 0 | `masked_log_softmax` | `traced_forward_backward` | 354868.2 | 278500.8 | 0.7848 | 2999.7 [2983.8–3007.3] |
| `1024x1024` | 0 | `masked_softmax` | `eager_forward` | 128043.2 | 82564.8 | 0.6448 | 2999.7 [2983.8–3007.3] |
| `1024x1024` | 0 | `masked_softmax` | `traced_forward` | 129843.0 | 86584.5 | 0.6668 | 2999.7 [2983.8–3007.3] |
| `1024x1024` | 0 | `masked_softmax` | `traced_forward_backward` | 338286.2 | 262916.2 | 0.7772 | 2999.7 [2983.8–3007.3] |
| `1024x1024` | 1 | `log_softmax` | `eager_forward` | 325606.5 | 252661.5 | 0.7760 | 2999.7 [2983.8–3007.3] |
| `1024x1024` | 1 | `log_softmax` | `traced_forward` | 327099.2 | 248806.8 | 0.7606 | 2999.7 [2983.8–3007.3] |
| `1024x1024` | 1 | `log_softmax` | `traced_forward_backward` | 921881.8 | 781706.5 | 0.8479 | 2999.7 [2983.8–3007.3] |
| `1024x1024` | 1 | `masked_log_softmax` | `eager_forward` | 323681.8 | 234202.0 | 0.7236 | 2999.7 [2983.8–3007.3] |
| `1024x1024` | 1 | `masked_log_softmax` | `traced_forward` | 322761.8 | 235057.2 | 0.7283 | 2999.7 [2983.8–3007.3] |
| `1024x1024` | 1 | `masked_log_softmax` | `traced_forward_backward` | 840104.5 | 667360.2 | 0.7944 | 2999.7 [2983.8–3007.3] |
| `1024x1024` | 1 | `masked_softmax` | `eager_forward` | 335349.0 | 211750.5 | 0.6314 | 2999.7 [2983.8–3007.3] |
| `1024x1024` | 1 | `masked_softmax` | `traced_forward` | 338733.8 | 205780.8 | 0.6075 | 2999.7 [2983.8–3007.3] |
| `1024x1024` | 1 | `masked_softmax` | `traced_forward_backward` | 842924.2 | 588000.5 | 0.6976 | 2999.7 [2983.8–3007.3] |

## Files

- `cells/{short,large}-t{1,4,8}.csv` — 17,550 raw timing rows with launch provenance (host, job, measured/observer masks, boost, governor, cap_khz, `mhz_before`, `mhz_after`, binary sha256).
- `summary.csv` — 117 paired comparisons produced by `python3 harvest.py` (0 > 3% slowdown).
- `jobs.tsv` — Slurm job submission table for jobs `11224`–`11231`.
- `logs/` — sanitized Slurm stdout/stderr logs for jobs `11224`–`11231` (work-dir prefix stripped; tracked via `git add -f`).
- `build.sbatch`, `dry.sbatch`, `cell.sbatch`, `cell.py`, `softmax_row.rs`, `submit.sh`, `harvest.py` — probe harness and harvest script.
