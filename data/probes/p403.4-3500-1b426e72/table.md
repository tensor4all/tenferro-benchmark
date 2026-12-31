BEFORE (pr_previous_head): 437bf9445ff8e20e4b43e5472e6d149142c85a69
AFTER  (pr_head):          1b426e72cb051c60ce54fc140260c2ec1cdd2e23

Suite source sha256 per pin:
- fft: `crates/tenferro-one-route-fft/examples/cpu_overhead_gate.rs`
  - BEFORE: a041dc30ead97b079a30eeddd02f15d7e67f9aaae7203caeaa2dccb5b1232813
  - AFTER:  a041dc30ead97b079a30eeddd02f15d7e67f9aaae7203caeaa2dccb5b1232813
- linalg: `crates/tenferro-one-route-linalg/examples/cpu_overhead_gate.rs`
  - BEFORE: 0f1293696296f431e4f09cb3997db7b3236dccbd4e44450c6eefad6764550de2
  - AFTER:  0f1293696296f431e4f09cb3997db7b3236dccbd4e44450c6eefad6764550de2

Gates: FFT n=4 diff <= 60 ns; SVD n=2 diff <= 200 ns; Cholesky n=2 diff <= 60 ns;
A/A control valid when <= max(5 ns, 10% of bare median). Other rows report only.

### FFT suite

| side | role | round | row | job | ours ns | bare ns | diff ns | A/A abs (limit) | valid | allocs ours/bare | MHz med/min | limit ns | gate |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | --- |
| BEFORE | pr_previous_head | r1 | fft n=4 | 10656 | 73.18 | 21.59 | 51.36 | 0.35 (5.00) | true | 0.00/1.00 | 2971.4/2968.7 | 60 | PASS |
| BEFORE | pr_previous_head | r1 | fft n=64 | 10656 | 141.53 | 97.93 | 44.17 | 0.33 (9.79) | true | 0.00/1.00 | 2974.0/2971.3 |  | REPORT |
| BEFORE | pr_previous_head | r1 | fft n=1024 | 10656 | 2058.40 | 2054.45 | 7.55 | 4.00 (205.44) | true | 0.00/1.00 | 2976.2/2975.7 |  | REPORT |
| BEFORE | pr_previous_head | r2 | fft n=4 | 10659 | 71.98 | 21.56 | 50.42 | 0.33 (5.00) | true | 0.00/1.00 | 2973.5/2970.0 | 60 | PASS |
| BEFORE | pr_previous_head | r2 | fft n=64 | 10659 | 144.00 | 97.40 | 46.97 | 0.57 (9.74) | true | 0.00/1.00 | 2976.1/2970.1 |  | REPORT |
| BEFORE | pr_previous_head | r2 | fft n=1024 | 10659 | 2074.45 | 2053.40 | 21.05 | 11.05 (205.34) | true | 0.00/1.00 | 2976.5/2976.0 |  | REPORT |
| AFTER | pr_head | r1 | fft n=4 | 10657 | 82.51 | 23.23 | 57.02 | 1.44 (5.00) | true | 0.00/1.00 | 2972.5/2967.1 | 60 | PASS |
| AFTER | pr_head | r1 | fft n=64 | 10657 | 152.63 | 104.03 | 45.66 | 3.73 (10.40) | true | 0.00/1.00 | 2974.4/2969.4 |  | REPORT |
| AFTER | pr_head | r1 | fft n=1024 | 10657 | 2059.95 | 2044.45 | 15.00 | 10.55 (204.45) | true | 0.00/1.00 | 2975.7/2975.0 |  | REPORT |
| AFTER | pr_head | r2 | fft n=4 | 10658 | 79.62 | 21.56 | 58.02 | 0.34 (5.00) | true | 0.00/1.00 | 2973.8/2969.7 | 60 | PASS |
| AFTER | pr_head | r2 | fft n=64 | 10658 | 148.13 | 97.43 | 51.06 | 0.20 (9.74) | true | 0.00/1.00 | 2975.1/2970.2 |  | REPORT |
| AFTER | pr_head | r2 | fft n=1024 | 10658 | 2040.45 | 2039.90 | -3.50 | 14.45 (203.99) | true | 0.00/1.00 | 2977.4/2976.9 |  | REPORT |

Ratio = AFTER / BEFORE on diff_median_ns (ours - bare overhead); < 1 means AFTER has lower overhead (gain).
| round | n | BEFORE diff ns | AFTER diff ns | ratio after/before |
| --- | ---: | ---: | ---: | ---: |
| r1 | 4 | 51.36 | 57.02 | 1.1102 |
| r1 | 64 | 44.17 | 45.66 | 1.0337 |
| r1 | 1024 | 7.55 | 15.00 | 1.9868 |
| r2 | 4 | 50.42 | 58.02 | 1.1507 |
| r2 | 64 | 46.97 | 51.06 | 1.0871 |
| r2 | 1024 | 21.05 | -3.50 | -0.1663 |

### Linalg ten-launch arms (job 10660)

Ten separate process launches per arm, alternating BEFORE and AFTER. `diff` is `ours - bare` in ns, median over the 30 paired blocks in each launch; median and range over the 10 launches. All rows valid (A/A control within limit); SVD n=2 limit 200 ns, Cholesky n=2 limit 60 ns (REPORT for the launch arms).

| row | arm | launches | ours median ns | ours range ns | bare median ns | bare range ns | diff median ns | diff range ns |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| svd n=2 | before | 10 | 1547.1 | [1539.3, 1590.6] | 1302.5 | [1295.9, 1310.6] | 245.8 | [240.0, 284.7] |
| svd n=2 | after | 10 | 1536.4 | [1527.0, 1554.1] | 1304.2 | [1295.1, 1314.0] | 231.6 | [224.1, 250.2] |
| svd n=8 | before | 10 | 6169.6 | [6083.1, 6248.9] | 5878.6 | [5818.3, 5989.5] | 260.1 | [230.2, 320.9] |
| svd n=8 | after | 10 | 6157.8 | [6046.9, 6247.6] | 5972.3 | [5817.0, 6007.1] | 235.2 | [122.8, 281.4] |
| svd n=32 | before | 10 | 50224.4 | [49864.2, 51108.7] | 50003.2 | [49589.2, 50381.8] | 236.1 | [-138.0, 734.2] |
| svd n=32 | after | 10 | 49857.2 | [49356.7, 50122.7] | 49678.2 | [49194.5, 49888.7] | 216.2 | [-45.5, 426.0] |
| cholesky n=2 | before | 10 | 320.8 | [291.1, 359.5] | 245.6 | [232.0, 261.7] | 66.9 | [40.5, 125.5] |
| cholesky n=2 | after | 10 | 299.6 | [285.4, 309.3] | 244.7 | [231.2, 256.5] | 51.2 | [41.4, 70.7] |
| cholesky n=8 | before | 10 | 519.0 | [479.6, 545.7] | 423.0 | [408.5, 454.1] | 90.4 | [46.6, 137.6] |
| cholesky n=8 | after | 10 | 479.3 | [465.3, 498.9] | 415.9 | [404.0, 432.9] | 60.8 | [39.0, 78.4] |
| cholesky n=32 | before | 10 | 2139.7 | [2091.7, 2179.5] | 2203.4 | [2176.2, 2324.7] | -57.8 | [-193.0, -26.7] |
| cholesky n=32 | after | 10 | 1990.2 | [1970.3, 2013.6] | 2077.6 | [2043.7, 2117.9] | -95.7 | [-115.3, -50.4] |
