# p457.1 — keyaki probe for `tensor4all/tenferro-rs#3517` (very wide f64 CPU `dot_general` projections and `#3527` + `t4a-private-gemm-x86#71` repairs)

## Resolved Revisions (40-hex Git SHAs)

| build label | `tensor4all/tenferro-rs` | `tensor4all/t4a-private-gemm-x86` | role |
| --- | --- | --- | --- |
| `v0191` | crates.io `tenferro-cpu = "=0.19.1"`, `tenferro-tensor = "=0.19.1"`, `cpueinsum = "=0.21.0"`, `tcontract = "=0.23.0"`, `colmat = "=0.37.1"`, `threadteam = "=0.7.6"` (no Git SHA; registry checksums locked in `locks/Cargo.v0191.lock`) | crates.io `t4a-private-gemm-x86 = 0.1.35` | Issue `#3517` release baseline |
| `main_125a5d6a` | `125a5d6a03eb3631ade7340828cff7076421f0e7` (`main`, PR #3542 `strided-* 0.19.7` pins) | crates.io `t4a-private-gemm-x86 = 0.1.35` | Current `main` unrepaired baseline |
| `pr3529_ceb49844` | `ceb498444097f5a8b0bc3e494ea614bfcddf5666` (PR #3529 `pi-deepseek-evo/3527-parallel-first-touch-main`, base `fe8ea54f856cb3fc66ad4168a4fc90422310e2fa`) | crates.io `t4a-private-gemm-x86 = 0.1.35` | `#3527` repair alone (contraction-only fresh-output parallel first-touch, `>= 1 MiB`, `depth > 64`) |
| `main_gemm71` | `125a5d6a03eb3631ade7340828cff7076421f0e7` (`main`) | `ca46e8966ba9e8b710097c7421111ec6fdc6184b` (`prototype/71-first-touch`, wide-only default strip claim `ncols >= 2*nrows`, `strips >= 4*dom_width`, base `b2a85d0fcb46693be863720ecebe1c8323e03574`) | `#71` repair alone |
| `pr3529_gemm71` | `ceb498444097f5a8b0bc3e494ea614bfcddf5666` (PR #3529) | `ca46e8966ba9e8b710097c7421111ec6fdc6184b` (`prototype/71-first-touch`) | Both `#3527` and `#71` repairs combined |

### Built Binaries & Lockfiles (Job `19125` on `keyaki`)

All 5 release binaries were built from scratch on `keyaki` with `rustc 1.100.0 (0ef1bc386 2026-11-09)` / `cargo 1.100.0 (3acc79c0c 2026-11-05)`. Exact lockfiles are archived in `locks/Cargo.<build>.lock` and recorded in `results/binaries_sha256.tsv`. No binaries are committed.

| build | `bin_sha256` | `lock_sha256` | build time (s) |
| --- | --- | --- | ---: |
| `v0191` | `77cca412b815b3e401f36039a6dcab20cd639d709f1ba6c365d526dabbec6cc0` | `5020b62fe39211aa9a8c792a9e0dc376ac35202b32998a869f65a6464989c36c` | 14.1 |
| `main_125a5d6a` | `2e1aba92272cc12c6b68cd427a34d3276c630c36690a43f7426bc993e6cbb618` | `adb74b2c4f3c87ef93ee6602d2f922782d59d57ad8063a4be35f2798659add65` | 61.1 |
| `pr3529_ceb49844` | `4c9616142035060c37e21ecf3d54f4db6f2a46b6d43868921bab1b142aa339f7` | `3df3c603e5c18b2f6ba11e2bbcc6a04b57dd4e6fb4a24c59a2bf19c07bbf4d97` | 55.5 |
| `main_gemm71` | `8becd0a05b22d2c56240527ee15cb1cacb3fcd323e9e2b09922d59092d0d2a47` | `15213c86623bd099a78be20eb43631dc6a65abff2b003d8e01c1501f81e07ca9` | 131.1 |
| `pr3529_gemm71` | `bba24f85a5e0f922f65e5819cb4e8884a8e343173733137e0ae8acf29fd072f1` | `770366540688a534959954f26c46f8d14ea5e975d709a1b943238165eb40382f` | 42.5 |

## Host, Job Provenance & Audit Summary

- **Host:** `keyaki` (AMD EPYC 7702P, 1 socket, 64 cores, SMT off, 1 NUMA node, 251 GiB RAM, Linux `6.8.0-107-generic`), submitted via `lab-job -w keyaki -t 60` from `primerose`.
- **Slurm allocation:** 60 CPUs (`Cpus_allowed_list=0-59`; partition `cpu` caps jobs at 60 CPUs and rejects `--exclusive`, keeping other jobs off the node). Full host telemetry is in `results/host_facts_full.txt`.
- **Full run job:** Slurm job `19125` (`p457-1-3517-full`), `2027-01-02T15:06:44+09:00` – `2027-01-02T15:55:36+09:00` (`48m52s`), `COMPLETED`, exit status `0`. Sanitized log: `logs/lab-job-19125.log`.
- **Row & cell completeness:** **2,340 data rows** in `results/rows.tsv` covering all **130** process cells × **4** arms = **520** summary groups in `summary.csv` / `summary.md` (`0` missing cells, `0` extra cells, `0` non-finite values):
  - Stage 1 (hero `500x2000x250000`, `60/32/16/8T`, `repeats = 5`): 400 rows
  - Stage 2 (4 control shapes, `60/32/16/8T`, `repeats = 5`): 1,600 rows
  - Stage 3 (boundary `500x65x250000`, `60T`, `repeats = 3`): 60 rows
  - Stage 4a (4 control shapes, `1T`, `repeats = 3`): 240 rows
  - Stage 4b (hero `500x2000x250000`, `1T`, `repeats = 2`): 40 rows
- **Correctness gate:** PASS — across all 2,340 rows, `max_abs_diff <= 1.279e-13`, `max_rel_diff <= 1.651e-15` (predeclared gate `< 1e-12`, all finite).
- **Host & clock gate:** PASS — `boost = 0`, `governor = performance`, `cpus_allowed = 0-59` on 2,340 / 2,340 rows; `mhz_med` spans `1989.8–2000.0 MHz` (`0` rows outside `[1980, 2020] MHz`). Note: `act50 < threads` occurred only on `rep = 0` of the short `500x2000x10741 @ 60T c_panels_into` cells (`48–54`, ~19 ms call; `act50 = 60` on `rep = 1..4`).
- **Acceptance / regression gates:**
  - **Fresh-output page-fault gate (`<= 1.05x`):** PASS — on `500x2000x250000` at `8/16/32/60T`, `a_dot_fresh` drops from `4.67x–19.40x` minor faults per output page (`v0191`, `main_125a5d6a`) to a rounded median of `1.000x` (`244,141`–`244,171` median faults for `244,141` output pages; individual repeats up to `244,317`, `1.0007x`) across `pr3529_ceb49844`, `main_gemm71`, and `pr3529_gemm71`.
  - **Touched `b_dot_into` regression gate (`<= +3%` vs `main_125a5d6a`):** PASS across all 130 cells. Worst slowdown across all 3 repaired builds is `+1.09%` (`pr3529_ceb49844` on `500x65x250000` and `500x2000x10741` at 60T); worst slowdown for `pr3529_gemm71` is `+0.36%` (`2000x2000x2000` at 8T).
  - **Combined performance (`pr3529_gemm71` vs `main_125a5d6a` at 60T hero):**
    - `a_dot_fresh`: `5294.4 ms` (`94.4 GF/s`, `4.74M` faults) -> `366.2 ms` (`1365.4 GF/s`, `244k` faults) — **14.46x faster**.
    - `b_dot_into`: `518.9 ms` (`963.5 GF/s`) -> `322.3 ms` (`1551.3 GF/s`) — **1.61x faster (`-37.9%`)**, surpassing `c_panels_into` (`407.1 ms`, `1228.3 GF/s`).
    - `d_colmat_direct`: `516.3 ms` (`968.5 GF/s`) -> `322.8 ms` (`1548.9 GF/s`) — **1.60x faster (`-37.5%`)**.
  - **Why both `#3527` and `#71` are needed:** `#71` alone (`main_gemm71`) fixes wide shapes (`500x2000x250000`, `500x2000x62500`, `500x2000x10741`, `500x65x250000`) and delivers the `-38%` (`-61%` at `k=65`) touched speedup, but intentionally does not trigger on non-wide/narrow shapes (`2000x2000x2000` and `500x2000x4096` at 60T), where `main_gemm71` still suffers `14.96x` / `19.32x` faults on genuinely fresh `rep = 0` allocations. Combining `#3527` + `#71` (`pr3529_gemm71`) holds `1.000x–1.008x` faults on non-wide `rep = 0` fresh outputs while keeping the full wide-strip speedup.

## Results Tables

### 60T Hero (`500x2000x250000`, `C` = 953.7 MiB = 244,141 pages, 500 GFLOP, `n = 5`)

| build | arm | med_ms | iqr_ms | med_gflops | med_ru_minflt | flt/page | act50 | mhz_med | alloc_behavior | selected_route |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `v0191` | `a_dot_fresh` | 5186.284 | 56.200 | 96.41 | 4,737,104 | 19.403 | 60.0 | 2000.0 | `fresh_output_reset_pool` | `alg=Faer;reason=Fused;fixed=None;exec=Some(Faer)` |
| `v0191` | `b_dot_into` | 514.533 | 5.328 | 971.75 | 0 | 0.000 | 60.0 | 2000.0 | `reused_pretouched_dst` | `alg=Faer;reason=Fused;fixed=None;exec=Some(Faer)` |
| `v0191` | `c_panels_into` | 432.194 | 23.036 | 1156.89 | 0 | 0.000 | 60.0 | 2000.0 | `reused_pretouched_dst_panels` | `panels=180;w=1389;last_w=1369;p0=(alg=Faer;reason=Fused;fixed=None;exec=Some(Faer))` |
| `v0191` | `d_colmat_direct` | 515.550 | 7.412 | 969.84 | 0 | 0.000 | 60.0 | 2000.0 | `reused_pretouched_dst_colmat` | `colmat::matmul(Par::Team(60))` |
| `main_125a5d6a` | `a_dot_fresh` | 5294.397 | 18.979 | 94.44 | 4,736,460 | 19.401 | 60.0 | 2000.0 | `fresh_output_reset_pool` | `alg=Faer;reason=Fused;fixed=None;exec=Some(Faer)` |
| `main_125a5d6a` | `b_dot_into` | 518.940 | 7.448 | 963.50 | 0 | 0.000 | 60.0 | 2000.0 | `reused_pretouched_dst` | `alg=Faer;reason=Fused;fixed=None;exec=Some(Faer)` |
| `main_125a5d6a` | `c_panels_into` | 458.983 | 2.151 | 1089.36 | 0 | 0.000 | 60.0 | 2000.0 | `reused_pretouched_dst_panels` | `panels=180;w=1389;last_w=1369;p0=(alg=Faer;reason=Fused;fixed=None;exec=Some(Faer))` |
| `main_125a5d6a` | `d_colmat_direct` | 516.250 | 0.863 | 968.52 | 0 | 0.000 | 60.0 | 2000.0 | `reused_pretouched_dst_colmat` | `colmat::matmul(Par::Team(60))` |
| `pr3529_ceb49844` | `a_dot_fresh` | 562.415 | 0.486 | 889.02 | 244,141 | 1.000 | 60.0 | 2000.0 | `fresh_output_reset_pool` | `alg=Faer;reason=Fused;fixed=None;exec=Some(Faer)` |
| `pr3529_ceb49844` | `b_dot_into` | 517.371 | 1.080 | 966.42 | 0 | 0.000 | 60.0 | 2000.0 | `reused_pretouched_dst` | `alg=Faer;reason=Fused;fixed=None;exec=Some(Faer)` |
| `pr3529_ceb49844` | `c_panels_into` | 460.568 | 10.839 | 1085.62 | 0 | 0.000 | 60.0 | 2000.0 | `reused_pretouched_dst_panels` | `panels=180;w=1389;last_w=1369;p0=(alg=Faer;reason=Fused;fixed=None;exec=Some(Faer))` |
| `pr3529_ceb49844` | `d_colmat_direct` | 515.080 | 0.618 | 970.72 | 0 | 0.000 | 60.0 | 2000.0 | `reused_pretouched_dst_colmat` | `colmat::matmul(Par::Team(60))` |
| `main_gemm71` | `a_dot_fresh` | 359.420 | 0.497 | 1391.13 | 244,144 | 1.000 | 60.0 | 2000.0 | `fresh_output_reset_pool` | `alg=Faer;reason=Fused;fixed=None;exec=Some(Faer)` |
| `main_gemm71` | `b_dot_into` | 324.009 | 0.677 | 1543.16 | 0 | 0.000 | 60.0 | 2000.0 | `reused_pretouched_dst` | `alg=Faer;reason=Fused;fixed=None;exec=Some(Faer)` |
| `main_gemm71` | `c_panels_into` | 409.289 | 5.982 | 1221.63 | 0 | 0.000 | 60.0 | 2000.0 | `reused_pretouched_dst_panels` | `panels=180;w=1389;last_w=1369;p0=(alg=Faer;reason=Fused;fixed=None;exec=Some(Faer))` |
| `main_gemm71` | `d_colmat_direct` | 324.810 | 0.677 | 1539.36 | 0 | 0.000 | 60.0 | 2000.0 | `reused_pretouched_dst_colmat` | `colmat::matmul(Par::Team(60))` |
| `pr3529_gemm71` | `a_dot_fresh` | 366.189 | 0.671 | 1365.41 | 244,141 | 1.000 | 60.0 | 2000.0 | `fresh_output_reset_pool` | `alg=Faer;reason=Fused;fixed=None;exec=Some(Faer)` |
| `pr3529_gemm71` | `b_dot_into` | 322.302 | 0.195 | 1551.34 | 0 | 0.000 | 60.0 | 2000.0 | `reused_pretouched_dst` | `alg=Faer;reason=Fused;fixed=None;exec=Some(Faer)` |
| `pr3529_gemm71` | `c_panels_into` | 407.061 | 4.343 | 1228.32 | 0 | 0.000 | 60.0 | 2000.0 | `reused_pretouched_dst_panels` | `panels=180;w=1389;last_w=1369;p0=(alg=Faer;reason=Fused;fixed=None;exec=Some(Faer))` |
| `pr3529_gemm71` | `d_colmat_direct` | 322.815 | 0.112 | 1548.87 | 0 | 0.000 | 60.0 | 2000.0 | `reused_pretouched_dst_colmat` | `colmat::matmul(Par::Team(60))` |

### Hero Scaling Across Threads (`500x2000x250000`, `32T` / `16T` / `8T` `n = 5`; `1T` `n = 2`)

| threads | build | `a_dot_fresh` ms (GF/s, flt/p) | `b_dot_into` ms (GF/s) | `c_panels_into` ms (GF/s) | `d_colmat_direct` ms (GF/s) |
| ---: | --- | --- | --- | --- | --- |
| 32 | `v0191` | 4194.756 (119.20, 15.336x) | 804.087 (621.82) | 617.450 (809.78) | 798.929 (625.84) |
| 32 | `main_125a5d6a` | 4217.561 (118.55, 15.355x) | 801.985 (623.45) | 617.650 (809.52) | 806.540 (619.93) |
| 32 | `pr3529_ceb49844` | 849.084 (588.87, 1.000x) | 808.156 (618.69) | 615.743 (812.03) | 806.985 (619.59) |
| 32 | `main_gemm71` | 592.686 (843.62, 1.000x) | 553.366 (903.56) | 613.903 (814.46) | 553.646 (903.10) |
| 32 | `pr3529_gemm71` | 593.748 (842.11, 1.000x) | 552.107 (905.62) | 612.130 (816.82) | 552.240 (905.40) |
| 16 | `v0191` | 3792.299 (131.85, 13.622x) | 1402.623 (356.48) | 1201.933 (416.00) | 1405.816 (355.67) |
| 16 | `main_125a5d6a` | 3797.574 (131.66, 13.612x) | 1411.858 (354.14) | 1203.238 (415.55) | 1407.822 (355.16) |
| 16 | `pr3529_ceb49844` | 1457.707 (343.00, 1.000x) | 1416.660 (352.94) | 1202.926 (415.65) | 1416.341 (353.02) |
| 16 | `main_gemm71` | 1138.948 (439.00, 1.000x) | 1086.917 (460.02) | 1200.108 (416.63) | 1086.545 (460.17) |
| 16 | `pr3529_gemm71` | 1124.504 (444.64, 1.000x) | 1082.150 (462.04) | 1200.273 (416.57) | 1082.454 (461.91) |
| 8 | `v0191` | 3087.341 (161.95, 4.673x) | 2559.347 (195.36) | 2419.605 (206.65) | 2561.301 (195.21) |
| 8 | `main_125a5d6a` | 3104.065 (161.08, 4.678x) | 2557.184 (195.53) | 2411.120 (207.37) | 2570.384 (194.52) |
| 8 | `pr3529_ceb49844` | 2646.327 (188.94, 1.000x) | 2583.016 (193.57) | 2429.935 (205.77) | 2580.281 (193.78) |
| 8 | `main_gemm71` | 2233.320 (223.88, 1.000x) | 2178.219 (229.54) | 2403.092 (208.06) | 2175.887 (229.79) |
| 8 | `pr3529_gemm71` | 2232.541 (223.96, 1.000x) | 2170.378 (230.38) | 2420.670 (206.55) | 2169.471 (230.47) |
| 1 | `v0191` | 19425.702 (25.74, 1.000x) | 19029.878 (26.27) | 19026.475 (26.28) | 19026.501 (26.28) |
| 1 | `main_125a5d6a` | 19471.275 (25.68, 1.000x) | 19072.557 (26.22) | 19091.506 (26.19) | 19072.445 (26.22) |
| 1 | `pr3529_ceb49844` | 19512.926 (25.62, 1.000x) | 19107.789 (26.17) | 19123.023 (26.15) | 19109.012 (26.17) |
| 1 | `main_gemm71` | 19503.768 (25.64, 1.000x) | 19072.803 (26.22) | 19095.174 (26.18) | 19076.171 (26.21) |
| 1 | `pr3529_gemm71` | 19489.391 (25.66, 1.000x) | 19090.993 (26.19) | 19110.731 (26.16) | 19101.195 (26.18) |

### 60T Control Shapes (`n = 5`; `500x65x250000` `n = 3`)

| shape | build | `a_dot_fresh` ms (GF/s, flt, flt/p) | `b_dot_into` ms (GF/s, vs `main`) | `c_panels_into` ms (GF/s) | `d_colmat_direct` ms (GF/s) |
| --- | --- | --- | --- | --- | --- |
| `500x2000x62500` | `v0191` | 1263.741 (98.91, 1,184,532, 19.407x) | 128.824 (970.32, -0.94%) | 94.650 (1320.65) | 128.603 (971.99) |
| `500x2000x62500` | `main_125a5d6a` | 1274.043 (98.11, 1,185,432, 19.422x) | 130.048 (961.19, baseline) | 99.215 (1259.89) | 129.712 (963.67) |
| `500x2000x62500` | `pr3529_ceb49844` | 142.722 (875.83, 61,036, 1.000x) | 131.024 (954.02, +0.75%) | 99.955 (1250.56) | 130.840 (955.36) |
| `500x2000x62500` | `main_gemm71` | 92.145 (1356.56, 61,036, 1.000x) | 82.959 (1506.76, -36.21%) | 100.914 (1238.67) | 82.554 (1514.17) |
| `500x2000x62500` | `pr3529_gemm71` | 92.493 (1351.46, 61,036, 1.000x) | 81.683 (1530.30, -37.19%) | 97.066 (1287.79) | 81.213 (1539.17) |
| `500x2000x10741` | `v0191` | 207.006 (103.78, 203,841, 19.432x) | 24.140 (889.88, -0.71%) | 18.806 (1142.29) | 25.256 (850.58) |
| `500x2000x10741` | `main_125a5d6a` | 205.603 (104.48, 203,842, 19.432x) | 24.313 (883.57, baseline) | 19.119 (1123.57) | 24.929 (861.73) |
| `500x2000x10741` | `pr3529_ceb49844` | 27.016 (795.16, 10,490, 1.000x) | 24.577 (874.08, +1.09%) | 19.319 (1111.95) | 25.102 (855.77) |
| `500x2000x10741` | `main_gemm71` | 21.981 (977.28, 10,491, 1.000x) | 19.598 (1096.15, -19.39%) | 19.198 (1118.96) | 19.644 (1093.59) |
| `500x2000x10741` | `pr3529_gemm71` | 21.801 (985.37, 10,490, 1.000x) | 19.440 (1105.03, -20.04%) | 19.385 (1108.16) | 19.350 (1110.17) |
| `500x2000x4096` | `v0191` | 9.944 (823.83, 0, 0.000x) | 10.167 (805.73, -3.89%) | 9.397 (871.75) | 10.432 (785.30) |
| `500x2000x4096` | `main_125a5d6a` | 9.774 (838.13, 0, 0.000x) | 10.578 (774.47, baseline) | 9.432 (868.57) | 10.463 (782.95) |
| `500x2000x4096` | `pr3529_ceb49844` | 9.914 (826.29, 0, 0.000x) | 10.234 (800.44, -3.25%) | 9.470 (865.00) | 10.440 (784.71) |
| `500x2000x4096` | `main_gemm71` | 9.671 (847.07, 0, 0.000x) | 9.899 (827.55, -6.42%) | 9.655 (848.47) | 10.342 (792.08) |
| `500x2000x4096` | `pr3529_gemm71` | 9.806 (835.42, 0, 0.000x) | 10.278 (797.00, -2.84%) | 9.690 (845.37) | 10.569 (775.13) |
| `2000x2000x2000` | `v0191` | 19.562 (817.91, 0, 0.000x) | 19.811 (807.63, +0.08%) | 25.113 (637.13) | 19.806 (807.84) |
| `2000x2000x2000` | `main_125a5d6a` | 19.511 (820.07, 0, 0.000x) | 19.795 (808.27, baseline) | 23.618 (677.46) | 19.756 (809.90) |
| `2000x2000x2000` | `pr3529_ceb49844` | 19.566 (817.73, 0, 0.000x) | 19.854 (805.89, +0.30%) | 29.588 (540.76) | 19.632 (815.01) |
| `2000x2000x2000` | `main_gemm71` | 19.446 (822.78, 0, 0.000x) | 19.803 (807.95, +0.04%) | 29.434 (543.59) | 19.764 (809.55) |
| `2000x2000x2000` | `pr3529_gemm71` | 19.372 (825.94, 0, 0.000x) | 19.721 (811.33, -0.37%) | 26.500 (603.78) | 19.620 (815.49) |
| `500x65x250000` | `v0191` | 4671.006 (3.48, 4,761,871, 19.505x) | 46.908 (346.42, +0.17%) | 17.730 (916.51) | 46.847 (346.88) |
| `500x65x250000` | `main_125a5d6a` | 4549.452 (3.57, 4,761,359, 19.503x) | 46.827 (347.02, baseline) | 17.468 (930.27) | 47.176 (344.46) |
| `500x65x250000` | `pr3529_ceb49844` | 90.057 (180.44, 244,141, 1.000x) | 47.339 (343.27, +1.09%) | 17.587 (923.96) | 46.591 (348.78) |
| `500x65x250000` | `main_gemm71` | 58.067 (279.85, 244,142, 1.000x) | 18.120 (896.81, -61.30%) | 17.660 (920.13) | 18.264 (889.74) |
| `500x65x250000` | `pr3529_gemm71` | 61.107 (265.93, 244,141, 1.000x) | 17.953 (905.12, -61.66%) | 17.881 (908.81) | 18.083 (898.62) |

### First-Repeat (`rep = 0`) Fresh-`mmap` Check on `<= 32 MiB` Shapes at `60T` (`a_dot_fresh`)

For `500x2000x4096` (`15.6 MiB`, `4,000` pages) and `2000x2000x2000` (`30.5 MiB`, `7,813` pages), `rep = 0` allocates fresh OS pages via `mmap`, after which glibc's dynamic `mmap_threshold` adapts up to `32 MiB` and serves later repeats from retained heap memory (`0` faults). Recording `rep = 0` isolates the true first-touch fault behavior where `#71`'s wide-only guard does not trigger (`main_gemm71` still faults `14.96x` / `19.32x`) while `#3527` (`pr3529_*`) holds `1.00x`:

| shape | build | `rep=0` wall_ms | `rep=0` GF/s | `rep=0` ru_minflt | `rep=0` flt/page |
| --- | --- | ---: | ---: | ---: | ---: |
| `500x2000x4096` | `v0191` | 73.333 | 111.71 | 77,133 | 19.283x |
| `500x2000x4096` | `main_125a5d6a` | 74.552 | 109.88 | 77,990 | 19.497x |
| `500x2000x4096` | `pr3529_ceb49844` | 10.922 | 750.01 | 4,020 | 1.005x |
| `500x2000x4096` | `main_gemm71` | 72.841 | 112.46 | 77,299 | 19.325x |
| `500x2000x4096` | `pr3529_gemm71` | 11.000 | 744.72 | 4,030 | 1.008x |
| `2000x2000x2000` | `v0191` | 130.075 | 123.01 | 116,553 | 14.918x |
| `2000x2000x2000` | `main_125a5d6a` | 124.749 | 128.26 | 116,218 | 14.875x |
| `2000x2000x2000` | `pr3529_ceb49844` | 21.742 | 735.91 | 7,818 | 1.001x |
| `2000x2000x2000` | `main_gemm71` | 124.407 | 128.61 | 116,898 | 14.962x |
| `2000x2000x2000` | `pr3529_gemm71` | 21.796 | 734.09 | 7,816 | 1.000x |

### Control Shapes Across Other Threads (`32T`, `16T`, `8T`, `1T` — `a_dot_fresh` and `b_dot_into` medians)

*(All 520 build × shape × thread × arm rows including `c_panels_into` and `d_colmat_direct` are in `summary.md` and `summary.csv`.)*

| shape | threads | `v0191` `a` / `b` ms | `main_125a5d6a` `a` / `b` ms | `pr3529_ceb49844` `a` / `b` ms | `main_gemm71` `a` / `b` ms | `pr3529_gemm71` `a` / `b` ms |
| --- | ---: | --- | --- | --- | --- | --- |
| `500x2000x62500` | 32 | 1031.364 / 207.290 | 1020.210 / 208.807 | 219.186 / 208.401 | 150.059 / 139.851 | 149.753 / 139.255 |
| `500x2000x62500` | 16 | 968.688 / 356.743 | 975.727 / 356.871 | 369.624 / 357.801 | 286.996 / 272.389 | 282.461 / 271.426 |
| `500x2000x62500` | 8 | 777.651 / 641.889 | 780.760 / 644.962 | 659.158 / 642.222 | 559.739 / 543.491 | 560.727 / 543.790 |
| `500x2000x62500` | 1 | 4885.754 / 4778.139 | 4872.048 / 4762.461 | 4889.144 / 4783.388 | 4892.841 / 4787.932 | 4875.676 / 4770.941 |
| `500x2000x10741` | 32 | 166.159 / 36.569 | 166.341 / 36.396 | 38.705 / 36.672 | 31.034 / 28.205 | 30.620 / 28.171 |
| `500x2000x10741` | 16 | 161.155 / 61.963 | 159.372 / 62.161 | 64.794 / 62.534 | 52.608 / 49.867 | 52.205 / 49.673 |
| `500x2000x10741` | 8 | 136.391 / 111.676 | 136.643 / 112.336 | 115.436 / 111.853 | 100.069 / 96.482 | 100.173 / 96.612 |
| `500x2000x10741` | 1 | 840.010 / 821.224 | 847.434 / 826.731 | 842.447 / 823.217 | 841.472 / 822.668 | 845.843 / 826.310 |
| `500x2000x4096` | 32 | 14.508 / 14.736 | 14.410 / 14.734 | 14.716 / 14.460 | 12.531 / 12.583 | 12.561 / 12.311 |
| `500x2000x4096` | 16 | 24.084 / 24.210 | 24.566 / 24.632 | 24.273 / 24.593 | 21.274 / 20.916 | 21.118 / 20.915 |
| `500x2000x4096` | 8 | 43.376 / 43.213 | 43.606 / 43.152 | 43.515 / 43.293 | 38.919 / 38.688 | 39.914 / 38.552 |
| `500x2000x4096` | 1 | 322.083 / 314.798 | 321.695 / 314.672 | 321.358 / 314.624 | 320.885 / 314.049 | 321.974 / 315.286 |
| `2000x2000x2000` | 32 | 24.797 / 25.466 | 24.920 / 25.653 | 24.916 / 25.625 | 24.584 / 25.493 | 24.843 / 25.470 |
| `2000x2000x2000` | 16 | 42.511 / 43.017 | 42.467 / 43.240 | 42.513 / 43.044 | 42.431 / 42.939 | 42.535 / 43.163 |
| `2000x2000x2000` | 8 | 80.076 / 80.532 | 80.066 / 80.130 | 80.246 / 80.141 | 80.705 / 80.076 | 80.400 / 80.420 |
| `2000x2000x2000` | 1 | 629.162 / 612.267 | 626.032 / 610.471 | 627.646 / 610.975 | 626.322 / 611.512 | 627.995 / 611.649 |

## Route & Allocation Behavior (All 5 Builds)

| arm | `alloc_behavior` | `selected_route` |
| --- | --- | --- |
| `a_dot_fresh` | `fresh_output_reset_pool` | `alg=Faer;reason=Fused;fixed=None;exec=Some(Faer)` |
| `b_dot_into` | `reused_pretouched_dst` | `alg=Faer;reason=Fused;fixed=None;exec=Some(Faer)` |
| `c_panels_into` | `reused_pretouched_dst_panels` | `panels=ceil(n/w);w=max(1,ceil(n/(3*T)));last_w=n-(panels-1)*w;p0=(alg=Faer;reason=Fused;fixed=None;exec=Some(Faer))` |
| `d_colmat_direct` | `reused_pretouched_dst_colmat` | `colmat::matmul(Par::Team(T))` (`Par::Seq` at `1T`) |

## Goal & Predeclared Protocol

Reproduce and measure the very wide dense column-major `f64` projection workload from [tensor4all/tenferro-rs#3517](https://github.com/tensor4all/tenferro-rs/issues/3517) (`[500, 2000] × [2000, 250000]`, no batch, no transpose; ~5 GiB working set) and its controls on a controlled single-socket 64-core AMD EPYC 7702P host (`keyaki`, 60 CPUs allowed), comparing `v0191`, `main_125a5d6a`, `pr3529_ceb49844`, `main_gemm71`, and `pr3529_gemm71`.

- **Environment:** `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `RAYON_NUM_THREADS=1`, `MALLOC_ARENA_MAX=4`.
- **Suite integration note:** Checked `benchmarks/cpu/einsum.yaml` and `benchmarks/cpu/perf_issues.yaml`. `cpu/einsum` is a multi-backend suite run on nightly hosted CI and `evo2` (30 GiB RAM), and `cpu/perf_issues` is generated for `src/bin/perf_issue_case.rs` against `extern/tenferro-rs`. Neither is a standalone 5 GiB / 60-thread contraction case list, so this probe lives as a self-contained crate under `data/probes/p457.1-3517-ceb49844/`.
- **Timing boundary:**
  - Untimed setup: `CpuEngine` / `Pool` creation, target-`(m, k)` warmup of `d`, `b`, and `c` (so worker `SERIAL_ENGINE` and `t4a-private-gemm-x86` packing buffers are initialized before `rep 0`), deterministic synthetic `A` (`m×k`) and `B` (`k×n`, 1-thread first-touch), reference product `C_ref` via `colmat::matmul`, and pre-touched `C_work`.
  - Between timed repeats of `b`, `c`, `d`, `C_work` is overwritten with a finite sentinel (`1.23456789e9`) outside the timer.
  - Inside the timer: only the declared operation (including fresh output allocation for `a_dot_fresh` after `engine.reset_buffer_pool()`) and completion synchronization.
  - One cell (`build × shape × threads`) per process invocation.
- **Repetition and pairing:** Alternating arm order (`fwd`: `a, b, c, d`; `rev`: `d, c, b, a`) across repeats (`repeats = 5` for MT hero & controls, `3` for 60T boundary & 1T controls, `2` for 1T hero).
- **Dry-run validation (Job `19121`, `keyaki`):** `p457-1-3517-dry` (`COMPLETED` exit `0` in `7m50s`) compiled all 5 builds and ran `2000x2000x2000` and `500x2000x4096` at `60T` (`repeats = 2`, 80 rows, `max_abs_diff = 0.0`), catching and fixing `c_panels_into` `rep 0` worker packing-buffer warmup prior to full Job `19125`.

## Files in This Directory

- `README.md` — this report.
- `summary.csv`, `summary.md` — complete 520-group harvested summary tables (`scripts/harvest.py` on `results/rows.tsv`).
- `results/rows.tsv` — raw 2,340-row measurement table from Job `19125`.
- `results/binaries_sha256.tsv` — binary and lockfile SHA-256 digests and release build times for all 5 builds.
- `results/host_facts_full.txt` — `keyaki` host, kernel, toolchain, CPU, memory, sysfs, and Git revision provenance captured inside Job `19125`.
- `locks/Cargo.<build>.lock` — exact Cargo lockfiles for all 5 builds.
- `logs/lab-job-19125.log` — sanitized Slurm job log (`status 0`, `<work>` path redaction).
- `probe_3517/` — self-contained Rust harness (`src/main.rs` and per-build `Cargo.*.toml` manifests).
- `scripts/` — `manifest.json`, `run_bench.py`, `harvest.py`, `run_dry.sh`, `run_full.sh`.

## What Is Not Covered

- Multi-socket / multi-NUMA hosts (e.g., dual-socket EPYC 7763 at 128 threads, 8 NUMA domains) — `keyaki` is single-socket, 1 NUMA node, max 60 CPUs allowed by Slurm.
- `64`-thread oversubscription (excluded because `keyaki` partition `cpu` caps jobs at 60 CPUs).
- `redesign/one-route` PR #3530 (measured separately in `data/probes/p428.1-keyaki-firsttouch/`).
- Non-`f64` dtypes, batched/transposed contractions, and `TENFERRO_FIRST_TOUCH_MODE=madvise` overrides.
