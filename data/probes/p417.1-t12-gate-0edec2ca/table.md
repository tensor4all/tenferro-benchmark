BEFORE (previous_head): 1b426e72cb051c60ce54fc140260c2ec1cdd2e23
AFTER  (pr_head):       0edec2cab3abc6dd0b389f2231221c32a8b64c69

Gate rows: FFT n=4 (limit 60 ns), n=64/1024 report; SVD n=2 (limit 200 ns),
n=8/32 report; Cholesky n=2 (limit 60 ns), n=8/32 report. Diff = median of
30 paired block differences (ours - bare); A/A control valid when
<= max(5 ns, 10% of bare median); INVALID is never PASS.

## Launch summary per arm (10 process launches per arm, alternating)

| suite | row | arm | launches | ours med ns | bare med ns | diff med ns | diff min ns | diff max ns | PASS | FAIL | INVALID | MHz med/min |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| fft | fft n=4 | BEFORE | 10 | 73.8 | 21.5 | 52.3 | 50.7 | 56.6 | 10 | 0 | 0 | 2981.4/2971.3 |
| fft | fft n=64 | BEFORE | 10 | 142.4 | 97.5 | 45.5 | 41.9 | 49.4 | 0 | 0 | 0 | 2983.2/2976.8 |
| fft | fft n=1024 | BEFORE | 10 | 2041.7 | 2039.7 | 1.7 | -31.4 | 31.1 | 0 | 0 | 0 | 2984.2/2976.3 |
| linalg | svd n=2 | BEFORE | 10 | 1583.8 | 1337.8 | 243.9 | 216.0 | 256.6 | 0 | 10 | 0 | 2976.0/2974.9 |
| linalg | svd n=8 | BEFORE | 10 | 6156.6 | 5900.4 | 252.7 | 227.9 | 291.4 | 0 | 0 | 0 | 2975.9/2974.5 |
| linalg | svd n=32 | BEFORE | 10 | 50205.8 | 49959.4 | 247.2 | 162.8 | 421.5 | 0 | 0 | 0 | 2975.7/2974.1 |
| linalg | cholesky n=2 | BEFORE | 10 | 301.2 | 232.3 | 69.4 | 40.6 | 77.1 | 3 | 7 | 0 | 2975.6/2974.0 |
| linalg | cholesky n=8 | BEFORE | 10 | 482.2 | 416.4 | 67.0 | 37.0 | 81.1 | 0 | 0 | 0 | 2975.1/2974.3 |
| linalg | cholesky n=32 | BEFORE | 10 | 1986.9 | 2077.8 | -93.5 | -128.0 | -35.1 | 0 | 0 | 0 | 2974.1/2973.0 |
| fft | fft n=4 | AFTER | 10 | 73.1 | 21.5 | 51.6 | 50.5 | 57.1 | 10 | 0 | 0 | 2980.2/2974.0 |
| fft | fft n=64 | AFTER | 10 | 141.3 | 96.7 | 44.3 | 43.3 | 51.1 | 0 | 0 | 0 | 2982.7/2977.4 |
| fft | fft n=1024 | AFTER | 10 | 2036.7 | 2036.5 | -2.5 | -20.1 | 34.5 | 0 | 0 | 0 | 2983.4/2978.4 |
| linalg | svd n=2 | AFTER | 10 | 1552.2 | 1332.3 | 222.3 | 216.9 | 236.6 | 0 | 10 | 0 | 2976.0/2975.3 |
| linalg | svd n=8 | AFTER | 10 | 6173.2 | 5951.2 | 236.0 | 153.1 | 320.1 | 0 | 0 | 0 | 2975.6/2975.0 |
| linalg | svd n=32 | AFTER | 10 | 49453.4 | 49285.8 | 194.1 | -102.2 | 322.5 | 0 | 0 | 0 | 2975.4/2975.0 |
| linalg | cholesky n=2 | AFTER | 10 | 302.5 | 244.0 | 61.8 | 44.6 | 75.4 | 5 | 5 | 0 | 2975.2/2974.8 |
| linalg | cholesky n=8 | AFTER | 10 | 497.2 | 420.6 | 81.2 | 46.3 | 106.2 | 0 | 0 | 0 | 2975.2/2974.3 |
| linalg | cholesky n=32 | AFTER | 10 | 1969.4 | 2069.8 | -101.2 | -171.4 | -28.4 | 0 | 0 | 0 | 2974.0/2972.5 |
