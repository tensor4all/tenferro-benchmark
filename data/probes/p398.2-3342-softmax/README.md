# p398.2 — evo2 softmax_row rows for tenferro-rs#3342

Quiet-host evo2 before/after measurement of the softmax_row kernels for
`tensor4all/tenferro-rs#3342`.

- **BEFORE (40-hex):** `7e677e6b8c1b11912cc45eac44556aa4511ee8eb` — merge base
  of PR #3342, revision role `pr_base`.
- **AFTER (40-hex):** `02a5b4a0e745dd3eae7bf9267d436f1447835263` — PR #3342 head,
  revision role `pr_head`.
- **Suite:** `crates/tenferro-ad/benches/softmax_row.rs` in
  `tensor4all/tenferro-rs`; SHA-256
  `3b289690c962ca7d778ee1827c96b6e8311a4e62583d9d323cc3d76b78c48a2e` at both
  revisions. Harness revision
  `1f83340c766fc48b0741600856b4185a25c1fab8`.
- **Host:** `EVO-X2` (AMD RYZEN AI MAX+ 395 w/ Radeon 8060S), `nproc` 16,
  `nproc_all` 16, governor `performance`, boost `0`, `scaling_max_freq`
  3000000 kHz, Slurm partition `perf`, `--exclusive`, 16 CPUs, 29000M. Per-row
  measured MHz: median 2964.1-2981.8, min 2952.4-2979.6; 0 rows below 2850 MHz.
- **Slurm job ids:** build 10330 (COMPLETED, exit 0, RunTime 00:04:40);
  cells-a 10331 (log_softmax + masked_log_softmax, 40 cases, COMPLETED, exit 0,
  RunTime 00:36:54); cells-b 10332 (masked_softmax, 20 cases, COMPLETED, exit
  0, RunTime 00:18:18). All on NodeList `EVO-X2`, NumCPUs 16.
- **Data folder on evo2:** `~/work/p398.2-3342-softmax/`.

## Method

60 paired cases at 1 thread (pinned to CPU 0): 20 `log_softmax` (10 cases x 2
rounds), 20 `masked_log_softmax` (10 cases x 2 rounds) and 20 `masked_softmax`
(10 cases x 2 rounds). Each cell job measured both kernels (before and after)
in the same job with alternating rounds ABBA (`before r1`, `after r1`,
`after r2`, `before r2`). Per case, each round value is Criterion's median ns;
the before and after medians are the medians of the two round medians, and the
ratio is `after_median_ns / before_median_ns` (< 1 means AFTER is faster).
Round agreement: `ROUND_DISAGREE (>1.05) = 0/60`.

## Criteria and result

Criterion for this rows PR: no case above +3.0 % (`after/before > 1.03`).

**Result: PASS** — maximum ratio 1.0298
(`masked_log_softmax/f64/262144x4/axis0/traced_forward`); **0/60 cases above
+3.0 %**, **0/60 cases above +5.0 %**.

Summary (same numbers as the analyze output; `summary.tsv`):

- ALL: n=60 geomean=0.9526 median=0.9710 min=0.8334 max=1.0298 >1.03=0 >1.05=0
- FORM `log_softmax`: n=20 geomean=0.9559 min=0.8334 max=1.0237 >1.05=0
- FORM `masked_softmax`: n=20 geomean=0.9523 min=0.8835 max=1.0276 >1.05=0
- FORM `masked_log_softmax`: n=20 geomean=0.9496 min=0.8431 max=1.0298 >1.05=0
- PATH `eager_forward`: n=15 geomean=0.9131 min=0.8334 max=1.0024 >1.05=0
- PATH `traced_forward`: n=15 geomean=0.9400 min=0.8609 max=1.0298 >1.05=0
- PATH `eager_backward`: n=15 geomean=0.9972 min=0.9749 max=1.0276 >1.05=0
- PATH `traced_forward_backward`: n=15 geomean=0.9621 min=0.9032 max=1.0237 >1.05=0

`rows.tsv` has 240 rows (12 cell result directories x 20 cases) with the full
recorder columns; `rows.csv` is the same data in CSV. `comparison.tsv` and
`comparison.csv` hold the 60-case before/after comparison, `summary.tsv` and
`summary.csv` hold the summary statistics, and `table.md` is the harvest table
repeated below. Raw per-cell records are in `results/`
(`before-`/`after-{log,masked-log,masked}-r{1,2}-{10331,10332}`) and the Slurm
job table is `jobs.tsv`; the job logs are in `logs/`.

## 60-case table

BEFORE (pr_base): 7e677e6b8c1b11912cc45eac44556aa4511ee8eb
AFTER  (pr_head): 02a5b4a0e745dd3eae7bf9267d436f1447835263

Ratio = AFTER / BEFORE on median ns per case (after_over_before); < 1 is faster AFTER.

## log_softmax (20 cases)

| case | before r1 ns | before r2 ns | after r1 ns | after r2 ns | before median ns | after median ns | ratio | ratio r1 | ratio r2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `log_softmax/f64/1024x1024/axis0/eager_backward` | 1165098.6 | 1153107.2 | 1150636.9 | 1145886.5 | 1159102.9 | 1148261.7 | 0.9906 | 0.9876 | 0.9937 |
| `log_softmax/f64/1024x1024/axis0/eager_forward` | 1204547.7 | 1201356.8 | 1176324.8 | 1173785.7 | 1202952.2 | 1175055.2 | 0.9768 | 0.9766 | 0.9771 |
| `log_softmax/f64/1024x1024/axis0/traced_forward` | 1202696.5 | 1196286.3 | 1178219.3 | 1177369.6 | 1199491.4 | 1177794.5 | 0.9819 | 0.9796 | 0.9842 |
| `log_softmax/f64/1024x1024/axis0/traced_forward_backward` | 3940354.7 | 3922217.2 | 4028625.2 | 4020249.3 | 3931286.0 | 4024437.2 | 1.0237 | 1.0224 | 1.0250 |
| `log_softmax/f64/1024x1024/axis1/eager_backward` | 1338326.2 | 1339799.6 | 1349995.8 | 1349146.4 | 1339062.9 | 1349571.1 | 1.0078 | 1.0087 | 1.0070 |
| `log_softmax/f64/1024x1024/axis1/eager_forward` | 1530394.0 | 1574664.0 | 1337594.7 | 1361212.2 | 1552529.0 | 1349403.4 | 0.8692 | 0.8740 | 0.8644 |
| `log_softmax/f64/1024x1024/axis1/traced_forward` | 1537067.1 | 1497449.4 | 1364256.9 | 1347231.0 | 1517258.2 | 1355743.9 | 0.8935 | 0.8876 | 0.8997 |
| `log_softmax/f64/1024x1024/axis1/traced_forward_backward` | 4952112.8 | 4850158.4 | 4887415.2 | 4935931.2 | 4901135.6 | 4911673.2 | 1.0022 | 0.9869 | 1.0177 |
| `log_softmax/f64/16x16/axis0/eager_backward` | 3899.3 | 3932.5 | 3894.1 | 3894.0 | 3915.9 | 3894.1 | 0.9944 | 0.9987 | 0.9902 |
| `log_softmax/f64/16x16/axis0/eager_forward` | 1989.8 | 2015.5 | 1663.3 | 1674.9 | 2002.7 | 1669.1 | 0.8334 | 0.8359 | 0.8310 |
| `log_softmax/f64/16x16/axis0/traced_forward` | 2507.5 | 2467.2 | 2191.2 | 2256.4 | 2487.3 | 2223.8 | 0.8940 | 0.8739 | 0.9146 |
| `log_softmax/f64/16x16/axis0/traced_forward_backward` | 6298.8 | 6373.0 | 5838.4 | 5759.4 | 6335.9 | 5798.9 | 0.9152 | 0.9269 | 0.9037 |
| `log_softmax/f64/16x16/axis1/eager_backward` | 4115.2 | 4061.5 | 4065.2 | 4046.0 | 4088.3 | 4055.6 | 0.9920 | 0.9878 | 0.9962 |
| `log_softmax/f64/16x16/axis1/eager_forward` | 1937.3 | 1991.2 | 1731.6 | 1753.0 | 1964.2 | 1742.3 | 0.8870 | 0.8938 | 0.8804 |
| `log_softmax/f64/16x16/axis1/traced_forward` | 2430.3 | 2448.2 | 2301.9 | 2300.9 | 2439.2 | 2301.4 | 0.9435 | 0.9472 | 0.9398 |
| `log_softmax/f64/16x16/axis1/traced_forward_backward` | 6557.5 | 6622.9 | 6354.4 | 6211.6 | 6590.2 | 6283.0 | 0.9534 | 0.9690 | 0.9379 |
| `log_softmax/f64/262144x4/axis0/eager_backward` | 1259384.1 | 1262878.9 | 1258460.8 | 1261102.4 | 1261131.5 | 1259781.6 | 0.9989 | 0.9993 | 0.9986 |
| `log_softmax/f64/262144x4/axis0/eager_forward` | 1400869.4 | 1385128.4 | 1396057.5 | 1392796.1 | 1392998.9 | 1394426.8 | 1.0010 | 0.9966 | 1.0055 |
| `log_softmax/f64/262144x4/axis0/traced_forward` | 1393787.5 | 1391480.0 | 1397712.3 | 1395102.1 | 1392633.8 | 1396407.2 | 1.0027 | 1.0028 | 1.0026 |
| `log_softmax/f64/262144x4/axis0/traced_forward_backward` | 4681377.2 | 4697527.3 | 4645715.1 | 4614397.5 | 4689452.2 | 4630056.3 | 0.9873 | 0.9924 | 0.9823 |

## masked_softmax (20 cases)

| case | before r1 ns | before r2 ns | after r1 ns | after r2 ns | before median ns | after median ns | ratio | ratio r1 | ratio r2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `masked_softmax/f64/1024x1024/axis0/eager_backward` | 882896.3 | 867301.7 | 897574.1 | 900991.8 | 875099.0 | 899282.9 | 1.0276 | 1.0166 | 1.0388 |
| `masked_softmax/f64/1024x1024/axis0/eager_forward` | 1400333.0 | 1337760.1 | 1208528.9 | 1215548.8 | 1369046.6 | 1212038.9 | 0.8853 | 0.8630 | 0.9086 |
| `masked_softmax/f64/1024x1024/axis0/traced_forward` | 1340334.7 | 1372930.2 | 1201982.2 | 1210749.6 | 1356632.4 | 1206365.9 | 0.8892 | 0.8968 | 0.8819 |
| `masked_softmax/f64/1024x1024/axis0/traced_forward_backward` | 3890977.6 | 3936154.2 | 3646688.4 | 3617000.6 | 3913565.9 | 3631844.5 | 0.9280 | 0.9372 | 0.9189 |
| `masked_softmax/f64/1024x1024/axis1/eager_backward` | 1256372.7 | 1242806.0 | 1231127.0 | 1240341.9 | 1249589.4 | 1235734.4 | 0.9889 | 0.9799 | 0.9980 |
| `masked_softmax/f64/1024x1024/axis1/eager_forward` | 1531142.3 | 1530597.0 | 1366066.1 | 1371615.3 | 1530869.6 | 1368840.7 | 0.8942 | 0.8922 | 0.8961 |
| `masked_softmax/f64/1024x1024/axis1/traced_forward` | 1558471.1 | 1516516.9 | 1357569.0 | 1359235.6 | 1537494.0 | 1358402.3 | 0.8835 | 0.8711 | 0.8963 |
| `masked_softmax/f64/1024x1024/axis1/traced_forward_backward` | 4918889.4 | 4808024.6 | 4405498.7 | 4379529.8 | 4863457.0 | 4392514.2 | 0.9032 | 0.8956 | 0.9109 |
| `masked_softmax/f64/16x16/axis0/eager_backward` | 4363.3 | 4264.5 | 4323.0 | 4301.4 | 4313.9 | 4312.2 | 0.9996 | 0.9908 | 1.0087 |
| `masked_softmax/f64/16x16/axis0/eager_forward` | 2299.4 | 2238.2 | 2088.1 | 2100.1 | 2268.8 | 2094.1 | 0.9230 | 0.9081 | 0.9383 |
| `masked_softmax/f64/16x16/axis0/traced_forward` | 3171.6 | 3135.4 | 2939.8 | 2938.0 | 3153.5 | 2938.9 | 0.9319 | 0.9269 | 0.9370 |
| `masked_softmax/f64/16x16/axis0/traced_forward_backward` | 7499.4 | 7405.8 | 6874.2 | 6972.6 | 7452.6 | 6923.4 | 0.9290 | 0.9166 | 0.9415 |
| `masked_softmax/f64/16x16/axis1/eager_backward` | 4560.5 | 4684.4 | 4663.4 | 4651.9 | 4622.4 | 4657.6 | 1.0076 | 1.0226 | 0.9931 |
| `masked_softmax/f64/16x16/axis1/eager_forward` | 2261.0 | 2203.6 | 2131.8 | 2135.4 | 2232.3 | 2133.6 | 0.9558 | 0.9429 | 0.9691 |
| `masked_softmax/f64/16x16/axis1/traced_forward` | 3111.9 | 3126.0 | 2991.3 | 3062.2 | 3118.9 | 3026.8 | 0.9704 | 0.9612 | 0.9796 |
| `masked_softmax/f64/16x16/axis1/traced_forward_backward` | 7577.3 | 7494.1 | 7259.4 | 7473.1 | 7535.7 | 7366.2 | 0.9775 | 0.9580 | 0.9972 |
| `masked_softmax/f64/262144x4/axis0/eager_backward` | 964960.9 | 954413.8 | 941808.0 | 945754.7 | 959687.4 | 943781.3 | 0.9834 | 0.9760 | 0.9909 |
| `masked_softmax/f64/262144x4/axis0/eager_forward` | 1410042.1 | 1404375.1 | 1400298.6 | 1396845.6 | 1407208.6 | 1398572.1 | 0.9939 | 0.9931 | 0.9946 |
| `masked_softmax/f64/262144x4/axis0/traced_forward` | 1414890.9 | 1400795.1 | 1398980.0 | 1398632.4 | 1407843.0 | 1398806.2 | 0.9936 | 0.9888 | 0.9985 |
| `masked_softmax/f64/262144x4/axis0/traced_forward_backward` | 4217371.2 | 4184513.4 | 4265865.0 | 4156993.1 | 4200942.3 | 4211429.0 | 1.0025 | 1.0115 | 0.9934 |

## masked_log_softmax (20 cases)

| case | before r1 ns | before r2 ns | after r1 ns | after r2 ns | before median ns | after median ns | ratio | ratio r1 | ratio r2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `masked_log_softmax/f64/1024x1024/axis0/eager_backward` | 1697866.8 | 1690084.5 | 1716642.0 | 1713788.3 | 1693975.6 | 1715215.1 | 1.0125 | 1.0111 | 1.0140 |
| `masked_log_softmax/f64/1024x1024/axis0/eager_forward` | 1351445.2 | 1529832.1 | 1222898.9 | 1214937.1 | 1440638.6 | 1218918.0 | 0.8461 | 0.9049 | 0.7942 |
| `masked_log_softmax/f64/1024x1024/axis0/traced_forward` | 1289916.4 | 1249791.6 | 1233966.3 | 1233422.4 | 1269854.0 | 1233694.4 | 0.9715 | 0.9566 | 0.9869 |
| `masked_log_softmax/f64/1024x1024/axis0/traced_forward_backward` | 4800043.7 | 4703201.6 | 4603759.8 | 4591102.4 | 4751622.7 | 4597431.1 | 0.9675 | 0.9591 | 0.9762 |
| `masked_log_softmax/f64/1024x1024/axis1/eager_backward` | 1904512.0 | 1929961.6 | 1934348.1 | 1934259.3 | 1917236.8 | 1934303.7 | 1.0089 | 1.0157 | 1.0022 |
| `masked_log_softmax/f64/1024x1024/axis1/eager_forward` | 1705131.2 | 1666635.9 | 1426103.3 | 1416591.4 | 1685883.5 | 1421347.4 | 0.8431 | 0.8364 | 0.8500 |
| `masked_log_softmax/f64/1024x1024/axis1/traced_forward` | 1674060.2 | 1645082.3 | 1425161.9 | 1432400.7 | 1659571.2 | 1428781.3 | 0.8609 | 0.8513 | 0.8707 |
| `masked_log_softmax/f64/1024x1024/axis1/traced_forward_backward` | 5999252.6 | 5843430.1 | 5522720.3 | 5609245.6 | 5921341.3 | 5565982.9 | 0.9400 | 0.9206 | 0.9599 |
| `masked_log_softmax/f64/16x16/axis0/eager_backward` | 4736.3 | 4811.3 | 4680.1 | 4648.0 | 4773.8 | 4664.1 | 0.9770 | 0.9881 | 0.9661 |
| `masked_log_softmax/f64/16x16/axis0/eager_forward` | 2390.4 | 2378.6 | 2138.6 | 2159.8 | 2384.5 | 2149.2 | 0.9013 | 0.8947 | 0.9080 |
| `masked_log_softmax/f64/16x16/axis0/traced_forward` | 3244.2 | 3360.4 | 3122.5 | 3098.5 | 3302.3 | 3110.5 | 0.9419 | 0.9625 | 0.9221 |
| `masked_log_softmax/f64/16x16/axis0/traced_forward_backward` | 7967.1 | 7910.0 | 7533.4 | 7721.5 | 7938.6 | 7627.4 | 0.9608 | 0.9456 | 0.9762 |
| `masked_log_softmax/f64/16x16/axis1/eager_backward` | 4910.4 | 4931.8 | 4908.0 | 4880.3 | 4921.1 | 4894.1 | 0.9945 | 0.9995 | 0.9896 |
| `masked_log_softmax/f64/16x16/axis1/eager_forward` | 2410.7 | 2318.5 | 2136.3 | 2164.8 | 2364.6 | 2150.6 | 0.9095 | 0.8862 | 0.9337 |
| `masked_log_softmax/f64/16x16/axis1/traced_forward` | 3306.3 | 3294.2 | 3091.2 | 3045.8 | 3300.2 | 3068.5 | 0.9298 | 0.9349 | 0.9246 |
| `masked_log_softmax/f64/16x16/axis1/traced_forward_backward` | 8111.1 | 8211.6 | 7831.7 | 7901.5 | 8161.4 | 7866.6 | 0.9639 | 0.9656 | 0.9622 |
| `masked_log_softmax/f64/262144x4/axis0/eager_backward` | 1763696.5 | 1703505.3 | 1690847.8 | 1689404.4 | 1733600.9 | 1690126.1 | 0.9749 | 0.9587 | 0.9917 |
| `masked_log_softmax/f64/262144x4/axis0/eager_forward` | 1443099.8 | 1441122.5 | 1438512.4 | 1452566.7 | 1442111.1 | 1445539.5 | 1.0024 | 0.9968 | 1.0079 |
| `masked_log_softmax/f64/262144x4/axis0/traced_forward` | 1470779.9 | 1451960.1 | 1508896.5 | 1500896.5 | 1461370.0 | 1504896.5 | 1.0298 | 1.0259 | 1.0337 |
| `masked_log_softmax/f64/262144x4/axis0/traced_forward_backward` | 5454316.7 | 5444339.0 | 5359137.5 | 5382548.0 | 5449327.8 | 5370842.8 | 0.9856 | 0.9825 | 0.9887 |
