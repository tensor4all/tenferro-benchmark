BEFORE (pr_base): 852e153543f4d67661506349fbd751490773650c
AFTER  (pr_head): 437bf9445ff8e20e4b43e5472e6d149142c85a69

Suite source sha256 per pin:
- fft: `crates/tenferro-one-route-fft/examples/cpu_overhead_gate.rs`
  - BEFORE: a041dc30ead97b079a30eeddd02f15d7e67f9aaae7203caeaa2dccb5b1232813
  - AFTER:  a041dc30ead97b079a30eeddd02f15d7e67f9aaae7203caeaa2dccb5b1232813
- linalg: `crates/tenferro-one-route-linalg/examples/cpu_overhead_gate.rs`
  - BEFORE: absent
  - AFTER:  0f1293696296f431e4f09cb3997db7b3236dccbd4e44450c6eefad6764550de2

Gates: FFT n=4 diff <= 60 ns; SVD n=2 diff <= 200 ns; Cholesky n=2 diff <= 60 ns;
A/A control valid when <= max(5 ns, 10% of bare median). Other rows report only.

### FFT suite

| side | role | round | row | job | ours ns | bare ns | diff ns | A/A abs (limit) | valid | allocs ours/bare | MHz med/min | limit ns | gate |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | --- |
| BEFORE | pr_base | r1 | fft n=4 | 10602 | 84.86 | 21.56 | 63.30 | 0.35 (5.00) | true | 0.00/1.00 | 2974.8/2969.5 | 60 | FAIL |
| BEFORE | pr_base | r1 | fft n=64 | 10602 | 154.13 | 97.16 | 56.87 | 0.17 (9.72) | true | 0.00/1.00 | 2976.4/2970.2 |  | REPORT |
| BEFORE | pr_base | r1 | fft n=1024 | 10602 | 2044.45 | 2045.45 | -1.00 | 7.50 (204.55) | true | 0.00/1.00 | 2978.9/2977.1 |  | REPORT |
| BEFORE | pr_base | r2 | fft n=4 | 10605 | 86.98 | 21.51 | 65.38 | 0.34 (5.00) | true | 0.00/1.00 | 2978.2/2976.4 | 60 | FAIL |
| BEFORE | pr_base | r2 | fft n=64 | 10605 | 152.89 | 97.46 | 55.63 | 0.17 (9.75) | true | 0.00/1.00 | 2981.0/2975.5 |  | REPORT |
| BEFORE | pr_base | r2 | fft n=1024 | 10605 | 2042.95 | 2050.95 | -8.45 | 7.45 (205.09) | true | 0.00/1.00 | 2983.6/2983.1 |  | REPORT |
| AFTER | pr_head | r1 | fft n=4 | 10603 | 72.83 | 21.55 | 51.24 | 0.34 (5.00) | true | 0.00/1.00 | 2976.6/2968.7 | 60 | PASS |
| AFTER | pr_head | r1 | fft n=64 | 10603 | 139.89 | 97.40 | 42.93 | 0.36 (9.74) | true | 0.00/1.00 | 2982.9/2977.1 |  | REPORT |
| AFTER | pr_head | r1 | fft n=1024 | 10603 | 2049.45 | 2059.90 | -9.55 | 3.00 (205.99) | true | 0.00/1.00 | 2982.7/2973.8 |  | REPORT |
| AFTER | pr_head | r2 | fft n=4 | 10604 | 72.81 | 21.51 | 51.34 | 0.34 (5.00) | true | 0.00/1.00 | 2979.5/2975.4 | 60 | PASS |
| AFTER | pr_head | r2 | fft n=64 | 10604 | 140.06 | 97.63 | 42.46 | 0.17 (9.76) | true | 0.00/1.00 | 2981.0/2976.5 |  | REPORT |
| AFTER | pr_head | r2 | fft n=1024 | 10604 | 2037.45 | 2045.95 | -9.55 | 10.50 (204.60) | true | 0.00/1.00 | 2983.0/2982.6 |  | REPORT |

### LINALG suite

| side | role | round | row | job | ours ns | bare ns | diff ns | A/A abs (limit) | valid | allocs ours/bare | MHz med/min | limit ns | gate |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | --- |
| AFTER | pr_head | r1 | svd n=2 | 10606 | 1576.2 | 1309.6 | 266.1 | 2.1 (130.96) | true | 1/3 | 2982.5/2976.8 | 200 | FAIL |
| AFTER | pr_head | r1 | svd n=8 | 10606 | 6200.5 | 5924.1 | 281.7 | 8.6 (592.41) | true | 1/3 | 2982.1/2976.8 |  | REPORT |
| AFTER | pr_head | r1 | svd n=32 | 10606 | 50585.8 | 50331.8 | 335.0 | 165.5 (5033.18) | true | 1/3 | 2981.8/2976.8 |  | REPORT |
| AFTER | pr_head | r1 | cholesky n=2 | 10606 | 328.0 | 230.7 | 96.3 | 0.8 (23.07) | true | 0/1 | 2981.5/2976.8 | 60 | FAIL |
| AFTER | pr_head | r1 | cholesky n=8 | 10606 | 524.6 | 426.7 | 97.3 | 1.9 (42.67) | true | 0/1 | 2980.9/2976.8 |  | REPORT |
| AFTER | pr_head | r1 | cholesky n=32 | 10606 | 2145.6 | 2191.5 | -46.1 | 4.7 (219.15) | true | 0/1 | 2980.1/2976.8 |  | REPORT |
| AFTER | pr_head | r2 | svd n=2 | 10607 | 1576.6 | 1312.1 | 264.6 | 2.1 (131.21) | true | 1/3 | 2981.8/2972.8 | 200 | FAIL |
| AFTER | pr_head | r2 | svd n=8 | 10607 | 6157.0 | 5865.1 | 289.3 | 6.1 (586.51) | true | 1/3 | 2981.6/2972.8 |  | REPORT |
| AFTER | pr_head | r2 | svd n=32 | 10607 | 50204.4 | 49766.2 | 386.5 | 177.7 (4976.62) | true | 1/3 | 2981.3/2975.4 |  | REPORT |
| AFTER | pr_head | r2 | cholesky n=2 | 10607 | 293.0 | 250.7 | 42.2 | 0.8 (25.07) | true | 0/1 | 2981.3/2975.4 | 60 | PASS |
| AFTER | pr_head | r2 | cholesky n=8 | 10607 | 491.7 | 420.9 | 70.2 | 1.2 (42.09) | true | 0/1 | 2980.6/2975.4 |  | REPORT |
| AFTER | pr_head | r2 | cholesky n=32 | 10607 | 2099.9 | 2193.3 | -93.2 | 4.0 (219.33) | true | 0/1 | 2979.1/2975.7 |  | REPORT |

Ratio = AFTER / BEFORE on diff_median_ns (ours - bare overhead); < 1 means AFTER has lower overhead (gain).
| round | n | BEFORE diff ns | AFTER diff ns | ratio after/before |
| --- | ---: | ---: | ---: | ---: |
| r1 | 4 | 63.30 | 51.24 | 0.8095 |
| r1 | 64 | 56.87 | 42.93 | 0.7549 |
| r1 | 1024 | -1.00 | -9.55 | 9.5500 |
| r2 | 4 | 65.38 | 51.34 | 0.7853 |
| r2 | 64 | 55.63 | 42.46 | 0.7633 |
| r2 | 1024 | -8.45 | -9.55 | 1.1302 |

### Released route (tenferro 0.19.1 from crates.io, job 10647)

Separate job of its own, ten launches `launch-1` … `launch-10`; released eager
concrete call alternating against the same bare `tlinalg` call on the same
input. Time above bare (`diff_median_ns`, ns), median and range over the 10
launches (`results/released-10647/summary.tsv`). All rows valid; all REPORT.

| row | launches | diff median ns | diff min ns | diff max ns | ours median ns | bare median ns | A/A abs median ns |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| svd n=2 | 10 | 1347.9 | 1335.5 | 1397.2 | 2623.1 | 1265.7 | 1.4 |
| svd n=8 | 10 | 1423.3 | 1366.5 | 1526.0 | 7316.6 | 5882.5 | 10.7 |
| svd n=32 | 10 | 3269.2 | 2757.3 | 3491.7 | 54301.8 | 51087.9 | 1245.2 |
| cholesky n=2 | 10 | 671.7 | 651.6 | 704.9 | 905.0 | 234.8 | 0.9 |
| cholesky n=8 | 10 | 665.1 | 636.8 | 700.3 | 1091.7 | 429.2 | 1.5 |
| cholesky n=32 | 10 | 515.8 | 483.4 | 554.0 | 2585.8 | 2069.7 | 3.8 |

Per-launch diffs are in `results/released-10647/launches-diff.tsv`; raw
per-launch records are in `results/released-10647/launch-1` … `launch-10`.
