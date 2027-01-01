# p422.1 — keyaki CPU probe for very wide f64 `dot_general` projections (`tensor4all/tenferro-rs#3517`)

Controlled single-socket 64-core EPYC 7702P (`keyaki`) investigation of the
~4.4× performance gap reported in `tensor4all/tenferro-rs#3517` for the very
wide column-major dense `f64` matrix product `[500, 2000] × [2000, 250000]`
(500 GFLOP; `A` = 7.6 MiB, `B` = 3.73 GiB, `C` = 953.7 MiB = 244,141 × 4 KiB
pages).

## Revisions, binaries, and Slurm jobs

Three probe binaries were compiled in release mode on `keyaki` with
`rustc 1.100.0 (0ef1bc386 2026-11-09)` / `cargo 1.100.0 (3acc79c0c 2026-11-05)`
from the same harness source (`scripts/probe_3517/src/main.rs`):

| build label | tenferro-cpu / tenferro-tensor | cpueinsum | tcontract | colmat | t4a-private-gemm-x86 | threadteam | rehearsal (19014) SHA-256 | timed (19047) SHA-256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `v0191-tt076` | `0.19.1` (crates.io, `default-features = false`, `dtype-c64`, `route-report`) | `0.21.0` | `0.23.0` | `0.37.1` | `0.1.35` | `0.7.6` | `dfd62218c68327f5ba656717c41f1899cb76b06768f1474bfff2c4796f6b750b` | `68f17496fd4bb9e76908ef6d29824236a56f0d346b9d7620c9108ceaa217fe27` |
| `v0191-tt075` | `0.19.1` (crates.io, same features) | `0.21.0` | `0.23.0` | `0.37.1` | `0.1.35` | `0.7.5` | `6338d377471fdcf5eb323a7e39c65f25d0c88de2a7c26a79af0dfdd8d8de63b1` | `8d9279aec2131ebe94b0e17adbc4245099717162dd031201d467a21f847f0dca` |
| `main` | `tensor4all/tenferro-rs` `main` at `39797dbbe1e7f9bee944c6672a69f06e577c036b` | `0.21.0` | `0.23.0` | `0.37.2` | `0.1.35` | `0.7.6` | `a9a626ecf3d2481143e1ea557a2b4712864a45e06da12525f5c9de4a068357b1` | `db6620e64d59e10304c4c2f3a78e44fa6468fdaf254a94200e66fe0800cce135` |

- **Source provenance & 40-hex Git SHA exception:**
  - `main`: built from a local Git checkout of `tensor4all/tenferro-rs` `main` at 40-hex SHA `39797dbbe1e7f9bee944c6672a69f06e577c036b` (`fix(cpu): drop duplicate MaskMap/MaskRef helpers from #3486 merge (#3513)`), locked by `locks/Cargo.main.lock` (SHA-256 `ca5c7ea121f2b6f637a7c046231656e1af87f95436639fa09f03cf4458e3d11f`).
  - `v0191-tt076` and `v0191-tt075` (**explicit exception to the 40-hex Git SHA rule**): built directly from published crates.io registry releases with no Git revision recorded in the build logs or manifests. Their source provenance is the locked registry versions and crates.io package SHA-256 checksums in `locks/Cargo.v0191-tt076.lock` (file SHA-256 `8a3e4138d07cfd2004c3dbdaed03536aecad8a4cf15bd0b87a87674975ea0586`) and `locks/Cargo.v0191-tt075.lock` (file SHA-256 `4065b9e4215988b13fc9ca5f857031185e1056b27e38e4ac77ac557a2e2fcadc`) — including `tenferro-cpu 0.19.1` (`930148fb…`), `tenferro-tensor 0.19.1` (`bca337e6…`), `cpueinsum 0.21.0` (`558acbdc…`), `tcontract 0.23.0` (`881ab941…`), `colmat 0.37.1` (`d9ee99c8…`), `t4a-private-gemm-x86 0.1.35` (`a0fc5acf…`), and `threadteam 0.7.6` (`2e0072f7…`) / `0.7.5` (`4140cc12…`) — together with the harness manifests `scripts/Cargo.*.toml` and `scripts/probe_3517/src/main.rs` (all three lockfiles resolve `strided-kernel 0.19.6`, `strided-view 0.19.6`, `t4a-private-gemm-x86 0.1.35`).
- **Slurm jobs** (full accounting and manifest links in `jobs.tsv`; note that the Slurm `.out`/`.err` logs do not echo binary digests directly — each job's digests are recorded in the per-job SHA-256 manifest linked below and in `jobs.tsv`):
  - **Job `19014`** (`p422-3517-reh`): partition `cpu`, node `keyaki`, `-c 60 --mem=240G`, TimeLimit `00:15:00`, `2027-01-01T12:29:14`–`12:41:36` JST (Elapsed `00:12:22`), `COMPLETED`, exit `0:0`. Binary hash manifest: `results/binaries_sha256.tsv`; host snapshot: `results/host_facts_rehearsal_19014.txt`. Built all three binaries, ran small rehearsal (`64x128x1024`, 128 rows) and single-call timing probe (`probe_once`, `500x2000x250000` at 1/60/64T, 12 rows).
  - **Job `19047`** (`p422-3517-timed`): partition `cpu`, node `keyaki`, `-c 60 --mem=240G`, TimeLimit `00:45:00`, `2027-01-01T12:53:33`–`13:27:34` JST (Elapsed `00:34:01`), `COMPLETED`, exit `0:0`. Binary hash manifest: `results/timed_binaries_sha256.tsv`; host snapshot: `results/host_facts_timed_19047.txt`. Rebuilt with the added `e`/`f`/`g` arms and ran all 7 measurement stages (1,381 timed rows, 86 verification pairs; 0 failed or truncated arms).

## Host facts (applies to every row)

The hardware topology, CPU/memory allocation masks, boost/governor, and THP settings below are host/job-level facts captured once at job start in `results/host_facts_rehearsal_19014.txt` and `results/host_facts_timed_19047.txt` (via `lscpu`, `/proc/self/status`, and sysfs), rather than per-row in-loop readings:

- **Host:** `keyaki` — AMD EPYC 7702P 64-Core Processor (Zen 2, AVX2+FMA, no AVX-512), 1 socket, 64 online cores (`lscpu` `CPU(s): 64`, `On-line CPU(s) list: 0-63`, `Thread(s) per core: 1`, SMT off), 251 GiB RAM, 1 NUMA node (`NUMA node0 CPU(s): 0-63`), L1d 2 MiB (64×32 KiB), L2 32 MiB (64×512 KiB), L3 256 MiB (16×16 MiB).
- **Kernel & OS:** `Linux keyaki 6.8.0-107-generic #107-Ubuntu SMP PREEMPT_DYNAMIC x86_64`.
- **Slurm allocation / mask (job-level snapshot):** partition `cpu` sets `MaxCPUsPerNode=60` (4 cores reserved by Slurm) and rejects `--exclusive`; requesting `-c 60 --mem=240G` reserved the node cleanly with `/proc/self/status` reporting `Cpus_allowed_list=0-59`, `Mems_allowed_list=0`. Because only 60 CPUs are allowed, `64T` oversubscribed the allocation in job `19014` and was dropped for job `19047` (threads `1, 4, 8, 16, 32, 60`).
- **Frequency / power / THP:** `boost=0`, `governor=performance`, `thp_enabled=[madvise]`, `thp_defrag=[madvise]`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `RAYON_NUM_THREADS=1`, `MALLOC_ARENA_MAX=4`.
- **Recorded CPU MHz across all rows:** The harness scans `/sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq` across all 64 online CPUs (`0-63`) after each arm and records only `(med, min, max)` without identifying which CPU supplied each minimum. Because CPUs `60-63` sit outside the `0-59` allocation mask (and additional CPUs are idle on `<60T` runs), `mhz_min` values below 2000 MHz are consistent with idle CPUs, though the sampler does not verify which CPU supplied each minimum:
  - `timed_rows.tsv` (1,381 rows): `mhz_med` `1999.1–2000.0 MHz`, `mhz_min` `1479.2–2000.0 MHz`, `mhz_max` `2000.0–2005.9 MHz`.
  - `probe_once_rows.tsv` (12 rows): `mhz_med` `1999.1–2000.0 MHz`, `mhz_min` `1599.4–1799.3 MHz`.
  - `rehearsal_rows.tsv` (128 rows): `mhz_med` `1997.5–2000.0 MHz`, `mhz_min` `1599.9–1997.0 MHz`.

## Arms tested

Each cell alternates arm order forward/reverse across repeats (`rep 0 fwd, rep 1 rev, …`) and records wall time, GF/s, minor page faults (`minflt` from `/proc/self/stat`), per-TID active CPU counts (`act50`, `act10`, `cpu/wall` from `/proc/self/task/*/schedstat`), sysfs CPU MHz, and the `tenferro-cpu` `DotRoute`.

| arm | operation | destination `C` handling |
| --- | --- | --- |
| `a_dot_fresh` | `CpuEngine::dot_general_read` after `engine.reset_buffer_pool()` | fresh unbacked allocation every call |
| `b_dot_into` | `CpuEngine::dot_general_read_into` | pre-touched (`vec![1.0; m*n]`) reused destination buffer |
| `c_panels_serial_into` | `3 * threads` contiguous column panels (`w = ceil(n / (3*T))`) via `team.run` + thread-local `CpuEngine::serial().dot_general_read_into` | pre-touched reused destination buffer |
| `d_colmat_direct` | direct `colmat::linalg::matmul::matmul(Par::Team(T))` | pre-touched reused destination buffer |
| `e_dot_into_fresh_zero` | `vec![0.0_f64; m*n]` + `CpuEngine::dot_general_read_into` | freshly allocated zeroed destination (`calloc`/anonymous `mmap`) inside timed region |
| `f_panels_fresh_zero` | `vec![0.0_f64; m*n]` + panel `serial.dot_general_read_into` | freshly allocated zeroed destination inside timed region |
| `g_dot_pooled` | `CpuEngine::dot_general_read` *without* `reset_buffer_pool()` | governed by `BufferPool` retention cap (`100 MiB` default vs `2 GiB` override) |

---

## Executive summary and root-cause findings

**We reproduced the gap in `tensor4all/tenferro-rs#3517` and ran targeted controls that strongly implicate two distinct layers inside `t4a-private-gemm-x86 0.1.35` (under `colmat 0.37.1` / `0.37.2`), with a compounding interaction in `tenferro-cpu`'s `BufferPool` retention cap:**

### 1. Primary layer (~11–12.8× slowdown on fresh output buffers): minor page-fault amplification when `t4a-private-gemm-x86::claims_strips` turns off above `k = 64`

- On `500×2000×250000` at 60T (`v0191-tt076`), `a_dot_fresh` takes **5570.45 ms** (`89.8 GF/s`) and `e_dot_into_fresh_zero` takes **5573.34 ms** (`89.7 GF/s`), whereas `b_dot_into` (pre-touched `C`) takes **507.34 ms** (`985.5 GF/s`, **11.0× faster**), `d_colmat_direct` takes **507.41 ms** (`985.4 GF/s`), `c_panels_serial_into` takes **433.74 ms** (`1152.8 GF/s`, **12.8× faster**), and `f_panels_fresh_zero` takes **440.09 ms** (`1136.1 GF/s`, **12.7× faster**).
- **Scheduling cutoff in `t4a-private-gemm-x86 0.1.35` (`src/lib.rs:1531–1536`, `1887–1908`) and hypothesized fault mechanism:**
  - For AVX2 `f64` (`mr = 12, nr = 4`) on a wide matrix (`ncols >= 2 * nrows`), `milli_par_tiling` sets `mf = 2` (`24` rows/job) and `nf = 8` (`32` cols/strip), giving `n_threads0 = ceil(500 / 24) = 21` row-jobs per 32-column strip.
  - Each column of `C` is `500 × 8 = 4,000 B` (≈ 1 × 4 KiB page), so all 21 row-jobs of a 32-column strip write into the same 31–32 4 KiB virtual pages.
  - `claims_strips(depth, ...)` claims whole 32-column strips per thread **only when `depth <= 64`**. For any `depth > 64` (`k = 65` or `k = 2000`), `claims_strips` returns `false`, and the domain work queue (`gtid.fetch_add(1)`) deals out individual `24 × 32` row-jobs in column-major order, allowing up to 21 row-jobs in a strip to be dispatched across concurrent workers targeting the same 31–32 unbacked 4 KiB pages of `C` during the first `kc` pass (`Accum::Replace`).
  - On any freshly `mmap`-allocated anonymous zero-page buffer (`a_dot_fresh`, `e_dot_into_fresh_zero`, or `g_dot_pooled` when `C` > `BufferPool` cap), aggregate `minflt` inflates to **`4,736,799`** for a buffer of only **`244,141`** pages (**19.40×** page-fault amplification at 60T, scaling from `1.00×` at 1T → `3.29×` at 4T → `4.71×` at 8T → `13.76×` at 16T → `15.35×` at 32T → `19.40×` at 60T). This is consistent with concurrent multi-thread minor page-fault contention on shared unbacked pages of each 32-column strip (note that aggregate `minflt` from `/proc/self/stat` does not directly establish exact per-page concurrent writer counts).
  - By contrast, `f_panels_fresh_zero` gives each worker disjoint contiguous column panels (`w = 1389` columns ≈ 5.3 MiB/panel), keeping aggregate `minflt` at **`244,142`** (**1.00×** `C` pages) and adding only **+6.35 ms** over pre-touched `c_panels_serial_into` (`440.09` vs `433.74 ms`) instead of **+5,066 ms**.
- **Experimental controls in job `19047` implicating the cutoff and pool cap:**
  1. **Strip-claim threshold (`k = 64` vs `k = 65` at 60T):** At `k = 64` (`claims_strips == true`), `a_dot_fresh` is **59.30 ms** (`minflt = 244,141` = 1.00× pages) and `e_dot_into_fresh_zero` is **55.27 ms** (`minflt = 244,142`). Adding a single column to `k` (`k = 65`, `claims_strips == false`) increases `a_dot_fresh` **80×** to **4754.96 ms** (`minflt = 4,765,372` = 19.52× pages) and `e_dot_into_fresh_zero` **86×** to **4754.05 ms** (`minflt = 4,766,958`).
  2. **`BufferPool` cap (`pool_cap_default` vs `pool_cap_2g` at 60T):** `tenferro-cpu`'s default `BufferPool` retention cap is `100 MiB`, so the `953.7 MiB` output of `500×2000×250000` is evicted and `munmap`'d after every `dot_general` call (`g_dot_pooled = 5554.72 ms`, `minflt = 4,736,653`). Setting `TENFERRO_BUFFER_POOL_MAX_RETAINED_BYTES=2147483648` (2 GiB) retains the output buffer across calls and drops `g_dot_pooled` **10.8×** to **513.28 ms** (`minflt = 0`), matching `b_dot_into` (`513.75 ms`).
  3. **Matches the downstream fresh-zero control in `tenferro-rs#3517`:** In the reporter's follow-up comment, `dot_general` (3.552 s) and `dot_general_into` into a freshly allocated zeroed output (3.548 s) were equally slow while fresh-zero panels ran in ~0.81 s — the same `a ≈ e >> f ≈ c` signature observed here (`5.57 s ≈ 5.57 s >> 0.44 s ≈ 0.43 s`).

### 2. Secondary layer (~1.17–1.37× wide-shape gap even at `minflt = 0`): scheduling regime above `k = 64`

- On the large target shape `500×2000×250000`, `b_dot_into` and `d_colmat_direct` nearly tie across all tested thread counts (within `≤0.13%` on `v0191-tt076` 1–60T and `≤0.31%` on `main` 4–60T: `507.34` vs `507.41 ms` at 60T on `v0191-tt076`; `506.25` vs `506.89 ms` at 60T on `main`), and they also nearly tie on the headline 60T cells for `500×2000×62500` (`127.87` vs `127.92 ms` on `v0191-tt076`; `132.85` vs `132.76 ms` on `main`) and `2000³` (`19.69` vs `19.62 ms` on `v0191-tt076`; `19.71` vs `19.66 ms` on `main`). **This shows no measurable wrapper penalty in `tenferro-cpu`, `cpueinsum`, or `tcontract` in the large target case.** (On shorter high-thread cells, median spread between `b_dot_into` and `d_colmat_direct` reaches several percent — e.g., on `main` `500×2000×4096` at 60T, `9.95` vs `10.65 ms` [6.5% apart], and on `v0191-tt076` `2000³` at 32T, `24.70` vs `26.19 ms` [5.7% apart].)
- Even with zero page faults (`minflt = 0`), `c_panels_serial_into` outperforms `b_dot_into`/`d_colmat_direct` on wide shapes at high thread counts (`≥ 8T`):
  - `500×2000×250000`: 60T **433.74 vs 507.34 ms** (`1.17×`, `1152.8 vs 985.5 GF/s`); 32T **613.77 vs 808.92 ms** (`1.32×`); 16T **1205.63 vs 1410.98 ms** (`1.17×`). At 4T `b_dot_into` wins (`4401.94` vs `4775.43 ms`), and at 1T they tie (`18986.59` vs `18959.42 ms`).
  - `500×2000×62500`: 60T **93.66 vs 127.87 ms** (`1.37×`, `1334.7 vs 977.5 GF/s`).
  - `500×2000×10741` (short final panel `last_w = 1`): 60T **18.91 vs 23.98 ms** (`1.27×`).
  - `500×2000×4096` (narrow): 60T **9.46 vs 10.16 ms** (`1.07×`).
  - `2000×2000×2000` (square control): **`b_dot_into` wins decisively** across all multi-thread counts (`19.69` vs `25.36 ms` at 60T, `24.70` vs `65.69 ms` at 32T, `41.90` vs `72.94 ms` at 16T), confirming that naive 1D column-panel splitting regresses square GEMM (too narrow panels `w = 12` at 60T, repeated `A` packing).
- The `k = 64` vs `k = 65` control strongly implicates the **same `claims_strips` cutoff** in this non-faulting gap too: at `k = 64` (`minflt = 0`), `b_dot_into` (**18.17 ms**) ties `c_panels_serial_into` (**18.04 ms**, ratio `1.007×`); at `k = 65` (`minflt = 0`), `b_dot_into` jumps to **48.08 ms** while `c_panels_serial_into` stays **19.11 ms** (`2.52×`). Hypotheses consistent with this behavior — though not individually isolated by hardware performance counters here — include higher atomic work-queue traffic from claiming 21 row-jobs per strip instead of 1 strip, `pack_rhs_job` spin-wait contention on `wide` matrices (where upfront `pack_rhs` is skipped), and concurrent store contention / false sharing across cache lines of the same 32-column strip.

### 3. Ruled-out factors and caveats

- **Route selection:** Every single `dot_general` / `dot_general_into` call across all versions, shapes, and threads took `alg=Faer;reason=Fused;fixed=None;exec=Some(Faer)`.
- **Worker participation:** All 60 threads were continuously active (`act50 = 60`, `act10 = 60`, `cpu/wall ≈ 60.0`) in every large-shape arm; thread starvation is ruled out.
- **`threadteam 0.7.5` vs `0.7.6`:** No meaningful difference (`500×2000×250000` 60T `b_dot_into` `508.29` vs `507.34 ms`, `a_dot_fresh` `5552.92` vs `5570.45 ms`).
- **`tenferro-rs main` (`39797dbb`, `colmat 0.37.2`) vs `v0.19.1` (`colmat 0.37.1`):** Same behavior on `main` (`500×2000×250000` 60T: `a` `5337.01 ms`, `e` `5353.78 ms`, `b` `506.25 ms`, `d` `506.89 ms`, `c` `436.04 ms`, `f` `441.95 ms`).
- **First-touch of `B` (`1t` vs `all`) on single-socket `keyaki`:** Effect differed by arm rather than being uniformly negligible: `b_dot_into` (`512.23` vs `516.43 ms`, `+0.8%`) and `e_dot_into_fresh_zero` (`5468.90` vs `5515.90 ms`, `+0.9%`) changed by `<1%`, whereas the panel arms rose under `all`-thread first-touch (`c_panels_serial_into`: `429.73` → `455.04 ms`, `+5.9%`; `f_panels_fresh_zero`: `428.77` → `487.72 ms`, `+13.7%`). Thus `B` first-touch does not explain the `~11×` fresh-buffer gap on 1-NUMA `keyaki`, though it slowed the panel arms. On the reporter's dual-socket, 8-NUMA EPYC 7763 (128T), cross-socket page placement of the 4 GiB `B` operand is an additional factor not exercised here.
- **Bimodal `a`/`e` on small shapes (`2000³`, `500×2000×4096`):** Output sizes are `30.5 MiB` and `15.6 MiB` (near glibc's dynamic `M_MMAP_THRESHOLD`), so alternating `fwd`/`rev` arm order sometimes satisfies `a` or `e` from glibc's retained heap (`minflt = 0`, `19.5 ms`) and sometimes via fresh anonymous `mmap` (`minflt = 116,281` vs `7,812` pages = `14.9×` faults, blowing `2000³` up from `19.6 ms` to `127 ms`!).

---

## Summary tables (key rows)

Full 285-group summary is in `timed_table.md` / `timed_summary.csv`; raw rows in `results/timed_rows.tsv`. All rows below are on `keyaki` (host/job snapshot facts from `results/host_facts_timed_19047.txt`: 64 online CPUs `0-63`, Slurm allocation mask `Cpus_allowed_list=0-59`, `boost=0`, `governor=performance`; per-row `MHz med = 2000`).

### 1. Main shape `500x2000x250000` at 60 threads (arms `a`–`g`, `v0191-tt076` / `v0191-tt075` / `main`)

| version | mode | arm | n | med_ms | iqr_ms | min..max ms | GF/s | act50 | cpu/wall | minflt | MHz med/min | vs `b_dot_into` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v0191-tt076` | `sweep` | `a_dot_fresh` | 5 | 5570.45 | 14.09 | 5450.37..5591.63 | 89.8 | 60 | 60.00 | 4,736,799 | 2000/1600 | 10.98× |
| `v0191-tt076` | `sweep` | `e_dot_into_fresh_zero` | 5 | 5573.34 | 45.72 | 5527.22..5602.32 | 89.7 | 60 | 60.01 | 4,735,745 | 2000/1628 | 10.99× |
| `v0191-tt076` | `sweep` | `b_dot_into` | 5 | 507.34 | 3.28 | 503.09..509.90 | 985.5 | 60 | 60.03 | 0 | 2000/1600 | 1.00× |
| `v0191-tt076` | `sweep` | `d_colmat_direct` | 5 | 507.41 | 1.96 | 505.12..509.62 | 985.4 | 60 | 60.03 | 0 | 2000/1559 | 1.00× |
| `v0191-tt076` | `sweep` | `c_panels_serial_into` | 5 | 433.74 | 10.59 | 420.85..446.23 | 1152.8 | 60 | 59.54 | 0 | 2000/1559 | 0.85× |
| `v0191-tt076` | `sweep` | `f_panels_fresh_zero` | 5 | 440.09 | 15.30 | 425.63..452.08 | 1136.1 | 60 | 59.54 | 244,142 | 2000/1599 | 0.87× |
| `v0191-tt076` | `pool_cap_default` | `g_dot_pooled` (100 MiB) | 5 | 5554.72 | 12.60 | 5452.25..5564.16 | 90.0 | 60 | 59.99 | 4,736,653 | 2000/1600 | 10.87× |
| `v0191-tt076` | `pool_cap_2g` | `g_dot_pooled` (2 GiB) | 5 | 513.28 | 0.69 | 511.94..514.54 | 974.1 | 60 | 60.06 | 0 | 2000/1600 | 1.00× |
| `v0191-tt075` | `sweep` | `a_dot_fresh` | 5 | 5552.92 | 42.71 | 5386.32..5598.25 | 90.0 | 60 | 59.99 | 4,737,032 | 2000/1649 | 10.92× |
| `v0191-tt075` | `sweep` | `e_dot_into_fresh_zero` | 5 | 5540.20 | 38.30 | 5510.33..5587.53 | 90.2 | 60 | 60.00 | 4,737,179 | 2000/1584 | 10.90× |
| `v0191-tt075` | `sweep` | `b_dot_into` | 5 | 508.29 | 1.77 | 505.10..510.51 | 983.7 | 60 | 60.03 | 0 | 2000/1618 | 1.00× |
| `v0191-tt075` | `sweep` | `c_panels_serial_into` | 5 | 445.65 | 4.96 | 438.86..451.97 | 1122.0 | 60 | 59.50 | 1 | 2000/1618 | 0.88× |
| `v0191-tt075` | `sweep` | `f_panels_fresh_zero` | 5 | 450.48 | 8.84 | 440.51..458.28 | 1109.9 | 60 | 59.57 | 244,142 | 2000/1584 | 0.89× |
| `main` (`39797dbb`) | `sweep` | `a_dot_fresh` | 5 | 5337.01 | 14.61 | 5323.32..5359.91 | 93.7 | 60 | 60.00 | 4,735,820 | 2000/1585 | 10.54× |
| `main` (`39797dbb`) | `sweep` | `e_dot_into_fresh_zero` | 5 | 5353.78 | 43.47 | 5339.52..5476.06 | 93.4 | 60 | 60.00 | 4,735,544 | 2000/1599 | 10.58× |
| `main` (`39797dbb`) | `sweep` | `b_dot_into` | 5 | 506.25 | 1.80 | 502.02..508.27 | 987.6 | 60 | 60.04 | 0 | 2000/1652 | 1.00× |
| `main` (`39797dbb`) | `sweep` | `d_colmat_direct` | 5 | 506.89 | 2.89 | 503.78..509.64 | 986.4 | 60 | 60.06 | 0 | 2000/1599 | 1.00× |
| `main` (`39797dbb`) | `sweep` | `c_panels_serial_into` | 5 | 436.04 | 13.49 | 420.86..446.07 | 1146.7 | 60 | 59.85 | 0 | 2000/1652 | 0.86× |
| `main` (`39797dbb`) | `sweep` | `f_panels_fresh_zero` | 5 | 441.95 | 18.43 | 429.35..454.86 | 1131.3 | 60 | 59.61 | 244,141 | 2000/1599 | 0.87× |

### 2. Thread scaling on `500x2000x250000` (`v0191-tt076`, `mode=sweep`, `b_touch=1t`)

| threads | `a_dot_fresh` ms (minflt) | `e_dot_into_fresh_zero` ms (minflt) | `b_dot_into` ms (GF/s) | `d_colmat_direct` ms (GF/s) | `c_panels_serial_into` ms (GF/s) | `f_panels_fresh_zero` ms (minflt) | `a/b` | `b/c` | `minflt(a)/244141` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 19356.65 (244,141) | 19394.10 (244,141) | 18986.59 (26.3) | 18962.29 (26.4) | 18959.42 (26.4) | 19394.80 (244,141) | 1.02× | 1.00× | 1.00× |
| 4 | 4809.21 (804,197) | 4803.96 (804,949) | 4401.94 (113.6) | 4397.51 (113.7) | 4775.43 (104.7) | 4884.56 (244,141) | 1.09× | 0.92× | 3.29× |
| 8 | 3138.33 (1,150,645) | 3132.40 (1,150,743) | 2563.19 (195.1) | 2563.20 (195.1) | 2446.01 (204.4) | 2503.50 (244,141) | 1.22× | 1.05× | 4.71× |
| 16 | 4001.31 (3,359,791) | 4010.38 (3,359,736) | 1410.98 (354.4) | 1410.37 (354.5) | 1205.63 (414.7) | 1239.92 (244,141) | 2.84× | 1.17× | 13.76× |
| 32 | 4316.05 (3,748,041) | 4314.01 (3,744,146) | 808.92 (618.1) | 808.42 (618.5) | 613.77 (814.6) | 634.40 (244,142) | 5.34× | 1.32× | 15.35× |
| 60 | 5570.45 (4,736,799) | 5573.34 (4,735,745) | 507.34 (985.5) | 507.41 (985.4) | 433.74 (1152.8) | 440.09 (244,142) | 10.98× | 1.17× | 19.40× |

`main` (`39797dbb`, `colmat 0.37.2`) thread scaling on `500x2000x250000`:

| threads | `a_dot_fresh` ms (minflt) | `e_dot_into_fresh_zero` ms (minflt) | `b_dot_into` ms (GF/s) | `d_colmat_direct` ms (GF/s) | `c_panels_serial_into` ms (GF/s) | `f_panels_fresh_zero` ms (minflt) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 4796.02 (807,262) | 4797.97 (805,665) | 4396.96 (113.7) | 4400.59 (113.6) | 4810.32 (103.9) | 4915.38 (244,141) |
| 16 | 3812.00 (3,344,063) | 3826.38 (3,332,870) | 1401.08 (356.9) | 1405.39 (355.8) | 1208.26 (413.8) | 1240.63 (244,141) |
| 32 | 4163.44 (3,743,442) | 4193.26 (3,741,349) | 804.72 (621.3) | 806.13 (620.3) | 613.69 (814.7) | 633.72 (244,142) |
| 60 | 5337.01 (4,735,820) | 5353.78 (4,735,544) | 506.25 (987.6) | 506.89 (986.4) | 436.04 (1146.7) | 441.95 (244,141) |

### 3. Control shapes at 60 threads (`v0191-tt076` and `main`, `mode=sweep`, `b_touch=1t`)

| version | shape (role) | `C` pages | `a_dot_fresh` ms (minflt) | `e_dot_into_fresh_zero` ms (minflt) | `b_dot_into` ms (GF/s) | `d_colmat_direct` ms (GF/s) | `c_panels_serial_into` ms (GF/s) | `f_panels_fresh_zero` ms (minflt) | `b/c` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v0191-tt076` | `500x2000x62500` (intermediate) | 61,036 | 1380.16 (1,184,836) | 1375.61 (1,184,955) | 127.87 (977.5) | 127.92 (977.2) | 93.66 (1334.7) | 97.32 (61,037) | 1.37× |
| `main` | `500x2000x62500` (intermediate) | 61,036 | 1381.45 (1,186,212) | 1372.21 (1,186,200) | 132.85 (940.9) | 132.76 (941.5) | 100.11 (1248.6) | 103.24 (61,037) | 1.33× |
| `v0191-tt076` | `500x2000x10741` (short final panel `last_w=1`) | 10,490 | 224.88 (203,748) | 222.02 (203,849) | 23.98 (896.0) | 24.54 (875.3) | 18.91 (1136.3) | 19.60 (10,577) | 1.27× |
| `main` | `500x2000x10741` (short final panel `last_w=1`) | 10,490 | 215.23 (203,850) | 213.47 (203,738) | 24.92 (862.2) | 25.54 (841.0) | 19.14 (1122.3) | 19.85 (10,491) | 1.30× |
| `v0191-tt076` | `500x2000x4096` (narrow, `15.6 MiB`) | 4,000 | 9.83 (0)* | 11.82 (0)* | 10.16 (806.7) | 10.52 (778.5) | 9.46 (865.7) | 11.59 (0) | 1.07× |
| `main` | `500x2000x4096` (narrow, `15.6 MiB`) | 4,000 | 10.45 (0)* | 79.73 (76,731)* | 9.95 (823.2) | 10.65 (769.4) | 9.18 (892.5) | 11.30 (0) | 1.08× |
| `v0191-tt076` | `2000x2000x2000` (square, `30.5 MiB`) | 7,813 | 19.17 (0)* | 22.55 (0)* | 19.69 (812.5) | 19.62 (815.6) | 25.36 (630.8) | 29.21 (0) | **0.78×** |
| `main` | `2000x2000x2000` (square, `30.5 MiB`) | 7,813 | 19.58 (0)* | 125.33 (116,281)* | 19.71 (811.8) | 19.66 (813.7) | 25.77 (620.8) | 29.08 (12) | **0.76×** |

*\*Note on `4096` and `2000³`: `15.6 MiB` and `30.5 MiB` sit near glibc's dynamic `M_MMAP_THRESHOLD`; repeats served from glibc's retained heap see `minflt = 0` (`~10 ms` / `~20 ms`), while repeats served via fresh anonymous `mmap` see `~19×` / `~15×` page-fault amplification (`~80 ms` / `~127 ms`). Full thread scaling `1/4/8/16/32/60T` for all controls is in `timed_table.md`.*

### 4. Strip-claim threshold check (`k = 64` vs `k = 65` on `500xKx250000` at 60T, `v0191-tt076`)

| shape | `claims_strips` | `a_dot_fresh` ms (minflt) | `e_dot_into_fresh_zero` ms (minflt) | `b_dot_into` ms (GF/s) | `c_panels_serial_into` ms (GF/s) | `f_panels_fresh_zero` ms (minflt) | `a/b` | `b/c` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `500x64x250000` | `true` (`depth <= 64`) | 59.30 (244,141) | 55.27 (244,142) | 18.17 (880.5) | 18.04 (887.0) | 43.42 (244,142) | 3.26× | **1.01×** |
| `500x65x250000` | `false` (`depth > 64`) | **4754.96 (4,765,372)** | **4754.05 (4,766,958)** | **48.08 (338.0)** | 19.11 (850.2) | 47.06 (244,142) | **98.9×** | **2.52×** |

### 5. `BufferPool` cap control (`500x2000x250000` at 60T, `v0191-tt076`)

| mode | `TENFERRO_BUFFER_POOL_MAX_RETAINED_BYTES` | `g_dot_pooled` ms (GF/s, minflt) | `b_dot_into` ms (GF/s, minflt) | `c_panels_serial_into` ms (GF/s, minflt) |
| --- | --- | ---: | ---: | ---: |
| `pool_cap_default` | default (`100 MiB < 953.7 MiB`) | **5554.72** (90.0 GF/s, **4,736,653**) | 511.10 (978.3, 0) | 493.38 (1013.4, 1) |
| `pool_cap_2g` | `2147483648` (`2 GiB > 953.7 MiB`) | **513.28** (974.1 GF/s, **0**) | 513.75 (973.2, 0) | 513.47 (973.8, 1) |

### 6. First-touch control on `B` (`1t` vs `all`, `500x2000x250000` at 60T, `v0191-tt076`, single NUMA node)

| `b_touch` | `b_dot_into` ms (GF/s) | `c_panels_serial_into` ms (GF/s) | `e_dot_into_fresh_zero` ms (minflt) | `f_panels_fresh_zero` ms (minflt) |
| --- | ---: | ---: | ---: | ---: |
| `1t` | 512.23 (976.1) | 429.73 (1163.5) | 5468.90 (4,735,566) | 428.77 (244,142) |
| `all` | 516.43 (968.2) | 455.04 (1098.8) | 5515.90 (4,737,155) | 487.72 (244,141) |

### 7. `threadteam 0.7.5` vs `0.7.6` control (`mode=sweep`, `b_touch=1t`)

| shape | threads | `v0191-tt075` `a` / `b` / `c` (ms) | `v0191-tt076` `a` / `b` / `c` (ms) |
| --- | ---: | ---: | ---: |
| `500x2000x250000` | 16 | 3987.41 / 1418.94 / 1214.06 | 4001.31 / 1410.98 / 1205.63 |
| `500x2000x250000` | 32 | 4310.96 / 813.43 / 616.87 | 4316.05 / 808.92 / 613.77 |
| `500x2000x250000` | 60 | 5552.92 / 508.29 / 445.65 | 5570.45 / 507.34 / 433.74 |
| `500x2000x4096` | 60 | 9.74 / 9.83 / 9.05 | 9.83 / 10.16 / 9.46 |
| `2000x2000x2000` | 60 | 19.42 / 19.50 / 25.04 | 19.17 / 19.69 / 25.36 |

### 8. Early rehearsal signal from job `19014` (`probe_once`, `500x2000x250000`, `v0191-tt076`, `n=1`)

Job `19014` caught the same minor page-fault amplification on a single call and confirmed that `64T` oversubscribes keyaki's 60-CPU Slurm allocation (`Cpus_allowed_list=0-59`):

| threads | `a_dot_fresh` ms (minflt) | `b_dot_into` ms (GF/s) | `c_panels_serial_into` ms (GF/s, cpu/wall) | `d_colmat_direct` ms (GF/s) | MHz med/min |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 19497.59 (244,642) | 19085.66 (26.2) | 19066.04 (26.2, 1.00) | 19048.61 (26.2) | 2000/1736 |
| 60 | 5144.07 (4,736,123) | 501.98 (996.1) | 416.08 (1201.7, 59.81) | 508.81 (982.7) | 2000/1599 |
| 64 (oversubscribed) | 4993.23 (4,566,774) | 515.47 (970.0) | 499.73 (1000.5, 50.41) | 517.49 (966.2) | 1999/1608 |

### 9. Full-output numerical verification

- `results/timed_verify.tsv`: **86 / 86** pairs verified across all shapes, modes, and versions. **82 / 86** pairs had exact `0.000000e0` maximum absolute difference; the remaining **4 / 86** (`500x2000x10741` at 60T `b_vs_c` and `b_vs_f` on both `v0191-tt076` and `main`, where `last_w = 1`) had `max_abs_diff = 1.278977e-13` (`rel_max_diff = 1.650666e-15`).
- `results/rehearsal_verify.tsv`: **28 / 28** pairs exact `0.000000e0`.
- `results/probe_once_verify.tsv`: **3 / 3** pairs exact `0.000000e0`.

---

## Benchmark-case and follow-up proposal

1. **Where the benchmark case belongs:**
   - **End-to-end contraction suite in `tensor4all/tenferro-benchmark`:** Add a wide-projection CPU contraction case group (optional/high-memory tier on 60+ core hosts such as `keyaki`, plus a scaled-down `500×2000×62500` / `500×2000×10741` tier for smaller hosts) covering:
     - Shapes: `[500, 2000] × [2000, 250000]` (target, ~5 GiB), `[500, 2000] × [2000, 62500]` (intermediate), `[500, 2000] × [2000, 10741]` (short final panel), `[500, 2000] × [2000, 4096]` (narrow), `[2000, 2000] × [2000, 2000]` (square guard against regressions).
     - Arms: `dot_general` (fresh / default `BufferPool`), `dot_general_into` (pre-touched reused `C`), `dot_general_into` (freshly allocated zeroed `C`), and a `colmat::matmul` direct control, recording wall time, GF/s, `minflt`, `DotRoute`, and full-output max abs/rel diff.
   - **Kernel-level microbenchmark in `t4a-private-gemm-x86` / `colmat`:** Add a `500×64×250000` vs `500×65×250000` vs `500×2000×250000` (and `2000³` guard) benchmark on both pre-touched and freshly zero-mapped destinations so any change to `claims_strips` is regression-gated at the kernel layer.
2. **Concrete engineering follow-ups (separate PRs in owning repos):**
   - **`t4a-private-gemm-x86` (primary candidate fix, unmeasured):** Evaluate generalizing `claims_strips` beyond `depth <= 64` whenever a wide matrix has enough column strips per domain member (e.g., `strips >= 2 * dom_width`, or strip-first claiming across `n` with `wide == true`). No patch has been implemented or benchmarked here; based on the `k = 64/65` and panel controls, such a change is aimed at both the `19.4×` aggregate minor page-fault amplification on freshly mapped destinations and the `1.17–1.37×` pre-touched wide-shape gap (`2.52×` at `k = 65`), and will require regression checks on the square-GEMM (`2000³`) and low-thread (`4T`) paths once implemented.
   - **`tenferro-cpu` (secondary / operational):** Document `TENFERRO_BUFFER_POOL_MAX_RETAINED_BYTES` for large-output repeated projections (`>100 MiB`), and evaluate whether `BufferPool` retention or parallel first-touch should be tuned once `t4a-private-gemm-x86` strip claiming is addressed.

## Files in this directory

- `README.md` — this report.
- `jobs.tsv` — Slurm accounting table for jobs `19014` and `19047`, linking each job to its binary SHA-256 manifest (`results/binaries_sha256.tsv`, `results/timed_binaries_sha256.tsv`) and host snapshot (`results/host_facts_*.txt`).
- `timed_table.md`, `timed_summary.csv` — full 285-group harvest of job `19047` (`results/timed_rows.tsv`).
- `probe_once_table.md`, `probe_once_summary.csv` — harvest of job `19014` single-call probe (`results/probe_once_rows.tsv`).
- `rehearsal_table.md`, `rehearsal_summary.csv` — harvest of job `19014` small rehearsal (`results/rehearsal_rows.tsv`).
- `results/` — raw TSV rows (`timed_rows.tsv`, `probe_once_rows.tsv`, `rehearsal_rows.tsv`), verification TSVs, binary SHA-256 manifests, and sanitized `host_facts_*.txt` (`$HOME` substituted for local home prefix).
- `locks/` — exact `Cargo.lock` snapshots for all three builds.
- `logs/` — sanitized Slurm `.out`/`.err` logs for jobs `19014` and `19047`.
- `scripts/` — probe harness (`probe_3517/src/main.rs`), `Cargo.*.toml`, `rehearsal.sbatch`, `timed.sbatch`, and `harvest.py`. No binaries are included.
