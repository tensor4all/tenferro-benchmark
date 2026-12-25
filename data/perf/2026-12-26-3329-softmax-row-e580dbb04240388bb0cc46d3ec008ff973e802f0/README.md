# `e580dbb04240388bb0cc46d3ec008ff973e802f0`: tenferro-rs#3329 softmax_row on evo2 vs `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4`

- **Measured `after` revision (40-hex):** `e580dbb04240388bb0cc46d3ec008ff973e802f0` (contained in `tensor4all/tenferro-rs` `main`; current `main` `1ef7bf54c71cf1f3d3b792ae30807ccb0808c1bf` is 3 commits ahead — `#3404`, `#3399`, `#3409` — none touching softmax).
- **Measured `before` revision (40-hex):** `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` (pre-`#3327` `main` baseline, contained in `main`).
- **Harness revision (40-hex):** `36a0c7ee6d0ec4a35e9de6a8b234db5ddd0763bc`.
- **Host / environment:** `EVO-X2` (`evo2`, AMD Ryzen AI MAX+ 395, Zen 5 / AVX-512), `nproc=16`, `nproc --all=16` (16 logical CPUs, SMT off), Slurm `partition=perf` (`--exclusive`, `afterany` chain, each job `<= 30 min`), `boost=0` (per-cpu, 16 CPUs; `whole_host=0`), `scaling_max_freq=3000000`, `governor=performance`, `timing_policy_version=2`, `rustc 1.100.1 (20ddd0171 2026-11-25)` (`commit-hash=20ddd01716a87c0fcf06ae4752d85a4abc15bcdf`, LLVM 23.1.5), `cargo 1.100.1 (3acc79c0c 2026-11-05)`.
- **Benchmark:** `crates/tenferro-ad/benches/softmax_row.rs` (`bench_sha256=560a55adca168e28b81e270dd06ce7fa66fa7bf4f8f9cedd0a2a967aca6aa381`), verified byte-for-byte identical (`cmp`) between `after` and `before` checkouts. Because `before` (`84c6c3f9b27df9f04fc7b173631d27d0ede8eca4`) has no `softmax_row` bench, `setup.sh` copies the bench file from `after` and appends a `[[bench]]` entry to `crates/tenferro-ad/Cargo.toml`.
- **Raw Criterion output:** retained under `~/work/p284.4-tf3329/` on `evo2`; only the per-cell summaries, metadata, and aggregated tables below are committed.

## Summary & Verdicts

### `#3329` Acceptance-Item Status

`tensor4all/tenferro-rs#3329` acceptance item **3b is NOT met**, so **`#3329` stays open** for investigating the cause of the 1T `softmax/f64/1024x1024/axis1` regression and fixing it.

| `#3329` item | status | evidence |
| --- | --- | --- |
| 1. Re-measure the 4 cases in alternating rounds; record and drop if not reproduced | **met** | All 4 original cases fail to repeat (`0/4` rounds `> 1.05`, jobs `4029`–`4044`) and remain **DROPPED**. |
| 2. Identify the cause of any remaining case before changing code | **not met** | None of the original 4 cases remain, but the 1T `axis1` regression below is uninvestigated with no isolating measurement. |
| 3a. Full 96-cell 1T/8T before/after grid | **met** | Recorded all 96 paired cases at 1T (jobs `4046`/`4045`, geomean `0.4887`) and 8T (jobs `4048`/`4047`, geomean `0.2838`). |
| 3b. No case faster at issue head (`f35823018`) becomes slower than old `main` (`84c6c3f9b`) | **not met** | Two 1T `softmax/f64/1024x1024/axis1` cases flipped from faster to slower: `traced_forward` `0.9792` → `1.2073` (`1,591,027` → `1,937,349 ns`) and `eager_forward` `0.8031` → `1.0165` (`1,479,456` → `1,943,960 ns`). |
| 3c. Fix PR | **not met** | Measurement-only PR; any code fix depends on isolating and resolving the 1T `axis1` regression. |

### 1. Alternating Focus Rounds for tenferro-rs#3329 (4 ABBA rounds, jobs 4029–4044)

All four cases listed in `tenferro-rs#3329` (`1024x1024`, unmasked, forward) were measured across **4 alternating rounds** (`r1`–`r4`, ABBA-ABBA order: `before, after, after, before, before, after, after, before`) at 1T (`cpus=0`) and 8T (`cpus=0-7`).

**All four cases fail to repeat (`0/4` rounds `> 1.05`) and are DROPPED:**

- **Dropped (1T):** `softmax/f64/1024x1024/axis0/eager_forward` — ratio median `1.0101` (`[0.9885, 1.0219]`, spread `0.0334`, `0/4 > 1.05`)
- **Dropped (1T):** `softmax/f64/1024x1024/axis0/traced_forward` — ratio median `1.0136` (`[1.0118, 1.0156]`, spread `0.0038`, `0/4 > 1.05`)
- **Dropped (8T):** `log_softmax/f32/1024x1024/axis1/eager_forward` — ratio median `0.7966` (`[0.7831, 0.8144]`, spread `0.0313`, `0/4 > 1.05`)
- **Dropped (8T):** `log_softmax/f32/1024x1024/axis1/traced_forward` — ratio median `0.7542` (`[0.7386, 0.7771]`, spread `0.0386`, `0/4 > 1.05`)

| revision_after (40-hex) | revision_before (40-hex) | threads | case | rounds | before med (spread) ns | after med (spread) ns | ratio med [min – max] (spread) | `> 1.05` | status | host | nproc | min active MHz (aft/bef) | jobs (after / before) |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | --- |
| `e580dbb04240388bb0cc46d3ec008ff973e802f0` | `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` | 1 | `softmax/f64/1024x1024/axis0/eager_forward` | 4 | 1749065.9 (53443.2) | 1765740.2 (6459.5) | 1.0101 [0.9885 – 1.0219] (0.0334) | 0/4 | **DROPPED** | EVO-X2 | 16 | 2966.6 / 2962.3 | 4030,4031,4034,4035 / 4029,4032,4033,4036 |
| `e580dbb04240388bb0cc46d3ec008ff973e802f0` | `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` | 1 | `softmax/f64/1024x1024/axis0/traced_forward` | 4 | 1741064.5 (3397.3) | 1765104.0 (9196.2) | 1.0136 [1.0118 – 1.0156] (0.0038) | 0/4 | **DROPPED** | EVO-X2 | 16 | 2965.4 / 2962.3 | 4030,4031,4034,4035 / 4029,4032,4033,4036 |
| `e580dbb04240388bb0cc46d3ec008ff973e802f0` | `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` | 8 | `log_softmax/f32/1024x1024/axis1/eager_forward` | 4 | 287790.5 (4317.5) | 227856.2 (8394.1) | 0.7966 [0.7831 – 0.8144] (0.0313) | 0/4 | **DROPPED** | EVO-X2 | 16 | 2964.2 / 2967.3 | 4038,4039,4042,4043 / 4037,4040,4041,4044 |
| `e580dbb04240388bb0cc46d3ec008ff973e802f0` | `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` | 8 | `log_softmax/f32/1024x1024/axis1/traced_forward` | 4 | 310225.7 (3940.9) | 233961.2 (8974.1) | 0.7542 [0.7386 – 0.7771] (0.0386) | 0/4 | **DROPPED** | EVO-X2 | 16 | 2964.4 / 2962.0 | 4038,4039,4042,4043 / 4037,4040,4041,4044 |

Between `#3327` (`f35823018ac1c3216434e7cdf57587285fe3a0e8`) and `e580dbb04240388bb0cc46d3ec008ff973e802f0`, `#3340` (`65bc17766`, which moved unmasked `f64` `softmax` forward onto `strided_nn::row`) is an estimate for the `1T softmax/f64/1024x1024/axis0` improvement (`~1.84 ms` / `1.076–1.093×` down to `~1.76 ms` / `1.010–1.014×`) **and** an equally plausible cause of the `1T softmax/f64/1024x1024/axis1` regression (`traced_forward`: `0.9792` → `1.2073`; `eager_forward`: `0.8031` → `1.0165`). No isolating measurement exists for either change, and the `strided-0.19.2` update (`#3333`) also lies between the two heads. At 8T, `log_softmax/f32/1024x1024/axis1` is `0.754–0.797×` vs `before`.

### 2. Full 96-Case Before/After Grid at 1T and 8T (jobs 4045–4048)

- **1T (job `4046` vs `4045`):** geomean `0.4887`, median `0.5461`, min `0.0670` (`softmax/f64/1024x1024/axis0/eager_backward`), max `1.2073` (`softmax/f64/1024x1024/axis1/traced_forward`). **1 of 96 cases exceeds `1.05`**, and **2 cases fail `#3329` acceptance item 3b** (both 1T `softmax/f64/1024x1024/axis1` forward cases were faster than old `main` at the `#3329` issue head `f35823018` and are now slower at `e580dbb0`):
  - `softmax/f64/1024x1024/axis1/traced_forward`: `1,604,681.9 ns` (IQR `4,966.7 ns`) → `1,937,348.6 ns` (IQR `540.2 ns`), ratio **`1.2073`** (matched active clocks `2973.5` / `2976.4 MHz`). At the `#3327` / `#3329` issue head (`f35823018`), this case was `1,591,027.3 ns` (`0.9792×`).
  - `softmax/f64/1024x1024/axis1/eager_forward`: `1,912,337.4 ns` (IQR `1,039.5 ns`) → `1,943,960.2 ns` (IQR `622.1 ns`), ratio **`1.0165`** (matched active clocks `2972.2` / `2976.2 MHz`). At the `#3327` / `#3329` issue head (`f35823018`), this case was `1,479,456 ns` (`0.8031×`).
  - Because item 3b is **not met**, `#3329` stays open for the `axis1` cause and fix (`#3340` is an equally plausible cause alongside the `strided-0.19.2` update `#3333`, with no isolating measurement).
  - The two 1T `#3329` cases remain `<= 1.05` in the full grid as well (`softmax/f64/1024x1024/axis0/traced_forward = 1.0391`, `eager_forward = 0.9769`).
- **8T (job `4048` vs `4047`):** geomean `0.2838`, median `0.3461`, min `0.0208` (`softmax/f64/1024x1024/axis0/eager_backward`), max `0.9566` (`log_softmax/f64/1024x1024/axis1/traced_forward`). **0 of 96 cases exceed `1.05`** (all 96 cases are `< 1.00`).

| revision_after (40-hex) | revision_before (40-hex) | threads | jobs (after/before) | host | nproc | after MHz (med) | before MHz (med) | cases | geomean | median | min | max | `> 1.05` |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `e580dbb04240388bb0cc46d3ec008ff973e802f0` | `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` | 1 | 4046 / 4045 | EVO-X2 | 16 | 2977.3 | 2971.5 | 96 | 0.4887 | 0.5461 | 0.0670 | 1.2073 | 1 |
| `e580dbb04240388bb0cc46d3ec008ff973e802f0` | `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` | 8 | 4048 / 4047 | EVO-X2 | 16 | 2967.0 | 2966.3 | 96 | 0.2838 | 0.3461 | 0.0208 | 0.9566 | 0 |

#### Grid cases `> 1.00` (all at 1T; 0 at 8T)

| revision_after (40-hex) | revision_before (40-hex) | threads | case | host | nproc | jobs (after/before) | MHz (after/before) | before med (IQR) ns | after med (IQR) ns | after / before |
| --- | --- | ---: | --- | --- | ---: | --- | --- | ---: | ---: | ---: |
| `e580dbb04240388bb0cc46d3ec008ff973e802f0` | `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` | 1 | `softmax/f64/1024x1024/axis1/traced_forward` | EVO-X2 | 16 | 4046 / 4045 | 2976.4 / 2973.5 | 1604681.9 (4966.7) | 1937348.6 (540.2) | **1.2073** |
| `e580dbb04240388bb0cc46d3ec008ff973e802f0` | `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` | 1 | `softmax/f64/1024x1024/axis0/traced_forward` | EVO-X2 | 16 | 4046 / 4045 | 2979.4 / 2970.2 | 1694613.9 (2512.6) | 1760869.3 (1664.8) | 1.0391 |
| `e580dbb04240388bb0cc46d3ec008ff973e802f0` | `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` | 1 | `softmax/f64/1024x1024/axis1/eager_forward` | EVO-X2 | 16 | 4046 / 4045 | 2976.2 / 2972.2 | 1912337.4 (1039.5) | 1943960.2 (622.1) | 1.0165 |

#### Grid breakdown by form and path (geomean `after / before`, 24 cases per cell)

| revision_after (40-hex) | revision_before (40-hex) | group | 1T geomean (min – max) | 8T geomean (min – max) |
| --- | --- | --- | --- | --- |
| `e580dbb04240388bb0cc46d3ec008ff973e802f0` | `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` | `softmax` | 0.4321 (0.0670 – 1.2073) | 0.2468 (0.0208 – 0.7513) |
| `e580dbb04240388bb0cc46d3ec008ff973e802f0` | `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` | `log_softmax` | 0.5706 (0.2834 – 0.9006) | 0.3618 (0.0770 – 0.9566) |
| `e580dbb04240388bb0cc46d3ec008ff973e802f0` | `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` | `masked_softmax` | 0.4234 (0.1174 – 0.7290) | 0.2348 (0.0359 – 0.6122) |
| `e580dbb04240388bb0cc46d3ec008ff973e802f0` | `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` | `masked_log_softmax` | 0.5464 (0.3442 – 0.8162) | 0.3093 (0.1024 – 0.7409) |
| `e580dbb04240388bb0cc46d3ec008ff973e802f0` | `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` | `eager_forward` | 0.6158 (0.4454 – 1.0165) | 0.4639 (0.2281 – 0.8037) |
| `e580dbb04240388bb0cc46d3ec008ff973e802f0` | `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` | `traced_forward` | 0.7103 (0.5134 – 1.2073) | 0.5206 (0.3309 – 0.9566) |
| `e580dbb04240388bb0cc46d3ec008ff973e802f0` | `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` | `eager_backward` | 0.2463 (0.0670 – 0.5384) | 0.0928 (0.0208 – 0.2248) |
| `e580dbb04240388bb0cc46d3ec008ff973e802f0` | `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` | `traced_forward_backward` | 0.5294 (0.3155 – 0.7531) | 0.2892 (0.1269 – 0.6101) |

## Slurm Jobs & Frequency Gate

All 21 Slurm jobs ran on `EVO-X2` (`partition=perf`, `--exclusive`, `nproc=16`, `nproc --all=16`, SMT off, boost off, governor `performance`, `afterany` dependency chain) and completed with `ExitCode=0:0` and `0` rows below `2850.0 MHz`.

| revision (40-hex) | job | cell | state | start → end (JST) | wall_s | host | nproc (`--all`) | active MHz min / med / max | rows `< 2850 MHz` |
| --- | ---: | --- | --- | --- | ---: | --- | --- | --- | ---: |
| `e580dbb04240388bb0cc46d3ec008ff973e802f0` + `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` | 4028 | `build` (both sides) | COMPLETED `0:0` | 03:40:42 → 03:44:57 | 255 | EVO-X2 | 16 (16) | n/a | n/a |
| `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` | 4029 | `focus-r1-before-t1` (`cpus=0`) | COMPLETED `0:0` | 03:44:58 → 03:45:28 | 26 | EVO-X2 | 16 (16) | 2962.3 / 2962.3 / 2962.3 | 0 / 2 |
| `e580dbb04240388bb0cc46d3ec008ff973e802f0` | 4030 | `focus-r1-after-t1` (`cpus=0`) | COMPLETED `0:0` | 03:45:28 → 03:45:58 | 26 | EVO-X2 | 16 (16) | 2965.4 / 2966.0 / 2966.6 | 0 / 2 |
| `e580dbb04240388bb0cc46d3ec008ff973e802f0` | 4031 | `focus-r2-after-t1` (`cpus=0`) | COMPLETED `0:0` | 03:45:58 → 03:46:29 | 26 | EVO-X2 | 16 (16) | 2965.5 / 2966.2 / 2966.9 | 0 / 2 |
| `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` | 4032 | `focus-r2-before-t1` (`cpus=0`) | COMPLETED `0:0` | 03:46:29 → 03:47:00 | 26 | EVO-X2 | 16 (16) | 2964.9 / 2965.6 / 2966.2 | 0 / 2 |
| `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` | 4033 | `focus-r3-before-t1` (`cpus=0`) | COMPLETED `0:0` | 03:47:00 → 03:47:31 | 26 | EVO-X2 | 16 (16) | 2973.6 / 2973.8 / 2974.1 | 0 / 2 |
| `e580dbb04240388bb0cc46d3ec008ff973e802f0` | 4034 | `focus-r3-after-t1` (`cpus=0`) | COMPLETED `0:0` | 03:47:32 → 03:48:02 | 26 | EVO-X2 | 16 (16) | 2980.2 / 2980.2 / 2980.3 | 0 / 2 |
| `e580dbb04240388bb0cc46d3ec008ff973e802f0` | 4035 | `focus-r4-after-t1` (`cpus=0`) | COMPLETED `0:0` | 03:48:02 → 03:48:32 | 26 | EVO-X2 | 16 (16) | 2978.6 / 2978.8 / 2979.1 | 0 / 2 |
| `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` | 4036 | `focus-r4-before-t1` (`cpus=0`) | COMPLETED `0:0` | 03:48:33 → 03:49:02 | 26 | EVO-X2 | 16 (16) | 2976.3 / 2976.4 / 2976.5 | 0 / 2 |
| `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` | 4037 | `focus-r1-before-t8` (`cpus=0-7`) | COMPLETED `0:0` | 03:49:02 → 03:49:29 | 22 | EVO-X2 | 16 (16) | 2962.0 / 2965.1 / 2968.2 | 0 / 2 |
| `e580dbb04240388bb0cc46d3ec008ff973e802f0` | 4038 | `focus-r1-after-t8` (`cpus=0-7`) | COMPLETED `0:0` | 03:49:29 → 03:49:53 | 19 | EVO-X2 | 16 (16) | 2964.2 / 2964.6 / 2965.1 | 0 / 2 |
| `e580dbb04240388bb0cc46d3ec008ff973e802f0` | 4039 | `focus-r2-after-t8` (`cpus=0-7`) | COMPLETED `0:0` | 03:49:56 → 03:50:20 | 20 | EVO-X2 | 16 (16) | 2966.0 / 2966.4 / 2966.9 | 0 / 2 |
| `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` | 4040 | `focus-r2-before-t8` (`cpus=0-7`) | COMPLETED `0:0` | 03:50:20 → 03:50:47 | 22 | EVO-X2 | 16 (16) | 2964.7 / 2966.4 / 2968.1 | 0 / 2 |
| `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` | 4041 | `focus-r3-before-t8` (`cpus=0-7`) | COMPLETED `0:0` | 03:50:47 → 03:51:13 | 22 | EVO-X2 | 16 (16) | 2963.1 / 2965.4 / 2967.7 | 0 / 2 |
| `e580dbb04240388bb0cc46d3ec008ff973e802f0` | 4042 | `focus-r3-after-t8` (`cpus=0-7`) | COMPLETED `0:0` | 03:51:13 → 03:51:37 | 20 | EVO-X2 | 16 (16) | 2964.4 / 2965.7 / 2966.9 | 0 / 2 |
| `e580dbb04240388bb0cc46d3ec008ff973e802f0` | 4043 | `focus-r4-after-t8` (`cpus=0-7`) | COMPLETED `0:0` | 03:51:37 → 03:52:02 | 19 | EVO-X2 | 16 (16) | 2964.8 / 2965.7 / 2966.6 | 0 / 2 |
| `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` | 4044 | `focus-r4-before-t8` (`cpus=0-7`) | COMPLETED `0:0` | 03:52:02 → 03:52:28 | 22 | EVO-X2 | 16 (16) | 2963.3 / 2965.3 / 2967.3 | 0 / 2 |
| `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` | 4045 | `grid-grid-before-t1` (`cpus=0`) | COMPLETED `0:0` | 03:52:28 → 04:14:17 | 1305 | EVO-X2 | 16 (16) | 2962.5 / 2971.5 / 2978.0 | 0 / 96 |
| `e580dbb04240388bb0cc46d3ec008ff973e802f0` | 4046 | `grid-grid-after-t1` (`cpus=0`) | COMPLETED `0:0` | 04:14:17 → 04:35:59 | 1298 | EVO-X2 | 16 (16) | 2969.1 / 2977.3 / 2980.1 | 0 / 96 |
| `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` | 4047 | `grid-grid-before-t8` (`cpus=0-7`) | COMPLETED `0:0` | 04:35:59 → 04:52:26 | 983 | EVO-X2 | 16 (16) | 2962.2 / 2966.3 / 2976.8 | 0 / 96 |
| `e580dbb04240388bb0cc46d3ec008ff973e802f0` | 4048 | `grid-grid-after-t8` (`cpus=0-7`) | COMPLETED `0:0` | 04:52:26 → 05:08:12 | 941 | EVO-X2 | 16 (16) | 2961.9 / 2967.0 / 2975.0 | 0 / 96 |

### Provenance scope

Frequency measurement notes: for 8T cells, `summarize.py` takes the maximum over the 8 pinned cores (`cpu0`–`cpu7`) at each timestamp sample, so a single slow core is invisible. In the summary tables above, "min active MHz" (`active MHz min` / `after_mhz_min` / `before_mhz_min`) is the minimum of the per-row `mhz_median` values (`2961.9 MHz` overall), not the observed sample minimum (`mhz_min`, `2936.9 MHz` overall).

Uncommitted `evo2` Slurm logs (`~/work/p284.4-tf3329/logs/`) and `scontrol show job` provide the build job (`4028`) wall time, Slurm `COMPLETED` / `0:0` states, Slurm start/end JST timestamps, and toolchain details (`LLVM version: 23.1.5`, `cargo 1.100.1 (3acc79c0c 2026-11-05)`).

Committed `results/<cell>/meta.txt` and `results/<cell>/rows.{tsv,csv}` record each measurement cell's job id, full 40-hex revisions, harness revision, thread count, CPU mask, partition, host, `nproc`, power state before/after, idle gate, rustc version/commit hash, benchmark-level wall time, and active-only measured MHz during Criterion's `[Collecting, Analyzing]` window.

## Files & Reproduction

- `focus_rounds.{tsv,csv}`: all 16 paired alternating focus-round rows (4 rounds × 4 cases).
- `focus_summary.{tsv,csv}`: per-case medians, spreads, min/max ratios, and `DROPPED` verdicts across the 4 alternating rounds.
- `comparison.{tsv,csv}`: all 192 paired 96-case grid rows (96 × 1T + 96 × 8T).
- `results/<cell>/{meta.txt,rows.tsv,rows.csv}`: per-cell job metadata and Criterion summaries for jobs `4029`–`4048`.

Reproduced from the committed `results/*/rows.tsv` via:

```bash
python3 -I data/perf/2026-12-26-3329-softmax-row-e580dbb04240388bb0cc46d3ec008ff973e802f0/analyze.py \
  data/perf/2026-12-26-3329-softmax-row-e580dbb04240388bb0cc46d3ec008ff973e802f0
```
