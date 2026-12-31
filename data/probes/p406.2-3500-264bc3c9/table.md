BEFORE (pr_base): 852e153543f4d67661506349fbd751490773650c
AFTER  (pr_head): 264bc3c9b2b866f2aa419b2aad06ab1b694785ea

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
| BEFORE | pr_base | r1 | fft n=4 | 10478 | 85.35 | 21.50 | 63.84 | 0.34 (5.00) | true | 0.00/1.00 | 2979.3/2977.7 | 60 | FAIL |
| BEFORE | pr_base | r1 | fft n=64 | 10478 | 153.63 | 97.00 | 56.60 | 0.27 (9.70) | true | 0.00/1.00 | 2980.4/2975.6 |  | REPORT |
| BEFORE | pr_base | r1 | fft n=1024 | 10478 | 2038.45 | 2044.40 | -6.00 | 5.00 (204.44) | true | 0.00/1.00 | 2983.0/2982.0 |  | REPORT |
| BEFORE | pr_base | r2 | fft n=4 | 10481 | 86.29 | 21.57 | 64.63 | 0.34 (5.00) | true | 0.00/1.00 | 2968.3/2957.0 | 60 | FAIL |
| BEFORE | pr_base | r2 | fft n=64 | 10481 | 152.36 | 97.37 | 55.13 | 1.40 (9.74) | true | 0.00/1.00 | 2971.3/2957.3 |  | REPORT |
| BEFORE | pr_base | r2 | fft n=1024 | 10481 | 2052.45 | 2055.45 | 4.05 | 7.45 (205.54) | true | 0.00/1.00 | 2970.0/2962.3 |  | REPORT |
| AFTER | pr_head | r1 | fft n=4 | 10479 | 85.76 | 21.63 | 64.08 | 0.34 (5.00) | true | 0.00/1.00 | 2962.3/2958.3 | 60 | FAIL |
| AFTER | pr_head | r1 | fft n=64 | 10479 | 155.63 | 97.33 | 58.40 | 1.07 (9.73) | true | 0.00/1.00 | 2973.2/2959.2 |  | REPORT |
| AFTER | pr_head | r1 | fft n=1024 | 10479 | 2115.95 | 2059.95 | 57.05 | 4.55 (206.00) | true | 0.00/1.00 | 2968.4/2966.7 |  | REPORT |
| AFTER | pr_head | r2 | fft n=4 | 10480 | 86.24 | 21.61 | 64.61 | 0.35 (5.00) | true | 0.00/1.00 | 2963.3/2961.1 | 60 | FAIL |
| AFTER | pr_head | r2 | fft n=64 | 10480 | 156.13 | 97.70 | 58.63 | 0.20 (9.77) | true | 0.00/1.00 | 2970.2/2955.6 |  | REPORT |
| AFTER | pr_head | r2 | fft n=1024 | 10480 | 2125.95 | 2069.45 | 55.50 | 13.50 (206.94) | true | 0.00/1.00 | 2966.9/2961.4 |  | REPORT |

### LINALG suite

| side | role | round | row | job | ours ns | bare ns | diff ns | A/A abs (limit) | valid | allocs ours/bare | MHz med/min | limit ns | gate |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | --- |
| AFTER | pr_head | r1 | svd n=2 | 10482 | 1731.7 | 1344.0 | 387.1 | 2.0 (134.40) | true | 1/3 | 2966.4/2957.7 | 200 | FAIL |
| AFTER | pr_head | r1 | svd n=8 | 10482 | 6446.4 | 6122.4 | 321.1 | 9.8 (612.24) | true | 1/3 | 2966.9/2957.7 |  | REPORT |
| AFTER | pr_head | r1 | svd n=32 | 10482 | 53630.1 | 52434.4 | 1012.1 | 1292.9 (5243.44) | true | 1/3 | 2967.0/2957.7 |  | REPORT |
| AFTER | pr_head | r1 | cholesky n=2 | 10482 | 353.4 | 227.2 | 126.0 | 0.7 (22.72) | true | 0/1 | 2966.7/2957.7 | 60 | FAIL |
| AFTER | pr_head | r1 | cholesky n=8 | 10482 | 533.7 | 408.3 | 124.9 | 0.5 (40.83) | true | 0/1 | 2966.3/2957.7 |  | REPORT |
| AFTER | pr_head | r1 | cholesky n=32 | 10482 | 2012.5 | 2208.5 | -197.0 | 3.4 (220.85) | true | 0/1 | 2965.0/2957.7 |  | REPORT |
| AFTER | pr_head | r2 | svd n=2 | 10483 | 1728.5 | 1333.4 | 399.7 | 2.3 (133.34) | true | 1/3 | 2968.9/2953.8 | 200 | FAIL |
| AFTER | pr_head | r2 | svd n=8 | 10483 | 6441.4 | 6121.8 | 312.4 | 13.3 (612.18) | true | 1/3 | 2968.1/2953.8 |  | REPORT |
| AFTER | pr_head | r2 | svd n=32 | 10483 | 53569.6 | 52604.1 | 1050.2 | 1275.2 (5260.41) | true | 1/3 | 2966.9/2953.8 |  | REPORT |
| AFTER | pr_head | r2 | cholesky n=2 | 10483 | 351.7 | 237.4 | 114.7 | 0.6 (23.74) | true | 0/1 | 2967.0/2953.8 | 60 | FAIL |
| AFTER | pr_head | r2 | cholesky n=8 | 10483 | 546.1 | 412.5 | 133.8 | 0.8 (41.25) | true | 0/1 | 2967.0/2953.8 |  | REPORT |
| AFTER | pr_head | r2 | cholesky n=32 | 10483 | 2017.2 | 2195.7 | -177.5 | 6.0 (219.57) | true | 0/1 | 2967.2/2956.7 |  | REPORT |

Ratio = AFTER / BEFORE on diff_median_ns (ours - bare overhead); < 1 means AFTER has lower overhead (gain).
| round | n | BEFORE diff ns | AFTER diff ns | ratio after/before |
| --- | ---: | ---: | ---: | ---: |
| r1 | 4 | 63.84 | 64.08 | 1.0038 |
| r1 | 64 | 56.60 | 58.40 | 1.0318 |
| r1 | 1024 | -6.00 | 57.05 | -9.5083 |
| r2 | 4 | 64.63 | 64.61 | 0.9997 |
| r2 | 64 | 55.13 | 58.63 | 1.0635 |
| r2 | 1024 | 4.05 | 55.50 | 13.7037 |
