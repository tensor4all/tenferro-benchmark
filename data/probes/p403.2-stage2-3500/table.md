BEFORE (pr_base): 0f840eee3eee9ed93be43c306695b778ff4817eb
AFTER  (pr_head): 2cc5adaa30a130d509297a7e79b57d9582dca1cd

| side | role | round | cell | op | n | job | ours ns | bare ns | diff ns | control ns | valid | allocs ours/bare | limit ns | gate | MHz med/min |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | --- | ---: |
| AFTER | pr_head | r1 | svd-2 | svd | 2 | 10379 | 1695.2 | 1306.6 | 388.1 | 4.4 | true | 1/3 | 200.0 | FAIL | 2981.8/2980.0 |
| AFTER | pr_head | r1 | svd-8 | svd | 8 | 10379 | 6370.4 | 5879.1 | 519.3 | 9.1 | true | 1/3 |  | REPORT | 2982.1/2979.9 |
| AFTER | pr_head | r1 | svd-32 | svd | 32 | 10379 | 53003.1 | 50295.1 | 2634.7 | 1377.5 | true | 1/3 |  | REPORT | 2982.0/2979.9 |
| AFTER | pr_head | r1 | cholesky-2 | cholesky | 2 | 10379 | 362.3 | 233.0 | 129.0 | 0.6 | true | 0/1 | 60.0 | FAIL | 2981.3/2965.5 |
| AFTER | pr_head | r1 | cholesky-8 | cholesky | 8 | 10379 | 558.0 | 406.3 | 151.8 | 0.8 | true | 0/1 |  | REPORT | 2981.5/2967.2 |
| AFTER | pr_head | r1 | cholesky-32 | cholesky | 32 | 10379 | 2174.2 | 2075.5 | 96.5 | 4.7 | true | 0/1 |  | REPORT | 2979.5/2963.8 |
| AFTER | pr_head | r2 | svd-2 | svd | 2 | 10380 | 1671.8 | 1277.7 | 393.8 | 3.6 | true | 1/3 | 200.0 | FAIL | 2983.0/2980.5 |
| AFTER | pr_head | r2 | svd-8 | svd | 8 | 10380 | 6344.0 | 5853.0 | 494.2 | 11.4 | true | 1/3 |  | REPORT | 2981.3/2979.4 |
| AFTER | pr_head | r2 | svd-32 | svd | 32 | 10380 | 53322.3 | 50871.9 | 2289.7 | 1173.5 | true | 1/3 |  | REPORT | 2981.2/2979.1 |
| AFTER | pr_head | r2 | cholesky-2 | cholesky | 2 | 10380 | 368.9 | 244.5 | 124.7 | 0.9 | true | 0/1 | 60.0 | FAIL | 2981.3/2979.4 |
| AFTER | pr_head | r2 | cholesky-8 | cholesky | 8 | 10380 | 548.7 | 421.1 | 128.6 | 3.1 | true | 0/1 |  | REPORT | 2981.7/2979.7 |
| AFTER | pr_head | r2 | cholesky-32 | cholesky | 32 | 10380 | 2168.2 | 2098.9 | 67.3 | 7.3 | true | 0/1 |  | REPORT | 2979.6/2975.7 |

Gate cells (absolute overhead against the bare arm, n = 2):
- AFTER r1 svd-2: diff 388.1 ns (limit 200 ns), valid=true, gate=FAIL (job 10379)
- AFTER r2 svd-2: diff 393.8 ns (limit 200 ns), valid=true, gate=FAIL (job 10380)
  round spread r1->r2: 1.47% (388.1 -> 393.8 ns)
- AFTER r1 cholesky-2: diff 129.0 ns (limit 60 ns), valid=true, gate=FAIL (job 10379)
- AFTER r2 cholesky-2: diff 124.7 ns (limit 60 ns), valid=true, gate=FAIL (job 10380)
  round spread r1->r2: 3.33% (129.0 -> 124.7 ns)
