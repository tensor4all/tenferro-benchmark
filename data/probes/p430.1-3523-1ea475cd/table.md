BEFORE (previous_head/base): 4611b2d66e55ca9e94ad090841f779bd44930402
AFTER  (pr_head):            1ea475cd3ca248c08965080c89bb9b59553df6fe

Gate rows: ops neg n=4 (limit 60 ns), contraction matmul 2x2 bare=plan (limit 60 ns).
Diff = median of 30 paired block differences (ours - bare); A/A control valid when
<= max(5 ns, 10% of bare median); INVALID is never PASS.
slow_gt1/slow_gt3 compare AFTER vs BEFORE on the row's primary metric
(diff_median_ns for gate rows, ours_median_ns otherwise).

| suite | row | role | before_ours_med_ns | after_ours_med_ns | ours_delta_pct | before_bare_med_ns | after_bare_med_ns | before_diff_med_ns | after_diff_med_ns | diff_delta_pct | before_PASS_FAIL_INVALID | after_PASS_FAIL_INVALID | mhz_before | mhz_after | slow_gt1 | slow_gt3 | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| contraction | dot_general A^H B A=400x12 B=400x4 dtype=c64 threads=1 baseline=seq | report | 3695.84 | 3581.94 | -3.08 | 3033.31 | 3023.35 | 654.53 | 555.89 | -15.07 | 0/0/0 | 0/0/0 | 2980.9 | 2979.7 | no | no |  |
| contraction | dot_general A^H B A=400x12 B=400x4 dtype=c64 threads=2 baseline=team-kept | report | 10729.22 | 10631.27 | -0.91 | 9752.10 | 9757.19 | 1037.56 | 963.72 | -7.12 | 0/0/0 | 0/0/0 | 2983.5 | 2982.9 | no | no |  |
| contraction | dot_general A^H B A=400x12 B=400x4 dtype=c64 threads=2 baseline=token-per-call | report | 10708.41 | 10618.47 | -0.84 | 16782.77 | 16827.82 | -5987.36 | -6137.70 | -2.51 | 0/0/0 | 0/0/0 | 2984.4 | 2984.8 | no | no |  |
| contraction | dot_general A^H B A=400x12 B=400x4 dtype=c64 threads=4 baseline=team-kept | report | 14180.81 | 14093.21 | -0.62 | 13221.18 | 13210.14 | 1129.77 | 1047.02 | -7.32 | 0/0/0 | 0/0/0 | 2984.4 | 2983.4 | no | no |  |
| contraction | dot_general A^H B A=400x12 B=400x4 dtype=c64 threads=4 baseline=token-per-call | report | 14299.01 | 14203.70 | -0.67 | 36341.71 | 36354.31 | -21906.91 | -22000.22 | -0.43 | 0/0/0 | 0/0/0 | 2984.8 | 2984.5 | no | no |  |
| contraction | dot_general A^H B A=400x60 B=400x60 dtype=c64 threads=1 baseline=seq | report | 132427.16 | 131885.23 | -0.41 | 131853.29 | 131336.78 | 627.52 | 595.38 | -5.12 | 0/0/0 | 0/0/0 | 2981.9 | 2981.1 | no | no |  |
| contraction | dot_general A^H B A=400x60 B=400x60 dtype=c64 threads=2 baseline=team-kept | report | 205709.37 | 206497.68 | 0.38 | 148749.58 | 148871.33 | 56501.03 | 57881.99 | 2.44 | 0/0/0 | 0/0/0 | 2981.4 | 2981.2 | no | no |  |
| contraction | dot_general A^H B A=400x60 B=400x60 dtype=c64 threads=2 baseline=token-per-call | report | 205686.68 | 206490.10 | 0.39 | 156342.32 | 156354.30 | 49071.99 | 49971.54 | 1.83 | 0/0/0 | 0/0/0 | 2981.9 | 2981.4 | no | no |  |
| contraction | dot_general A^H B A=400x60 B=400x60 dtype=c64 threads=4 baseline=team-kept | report | 247416.24 | 247770.54 | 0.14 | 167047.58 | 167191.52 | 80484.01 | 80732.92 | 0.31 | 0/0/0 | 0/0/0 | 2981.8 | 2981.6 | no | no |  |
| contraction | dot_general A^H B A=400x60 B=400x60 dtype=c64 threads=4 baseline=token-per-call | report | 247204.94 | 247807.46 | 0.24 | 189850.33 | 190240.79 | 57239.27 | 57843.49 | 1.06 | 0/0/0 | 0/0/0 | 2981.4 | 2981.1 | no | no |  |
| contraction | matmul 2x2 bare=plan | gate | 513.69 | 220.00 | -57.17 | 126.65 | 118.64 | 386.82 | 101.31 | -73.81 | 0/6/0 | 0/6/0 | 2982.8 | 2981.3 | no | no |  |
| contraction | matmul m=400 k=12 n=4 dtype=c64 shapes=1 threads=1 baseline=seq | report | 2689.67 | 2425.67 | -9.82 | 2094.89 | 2143.15 | 595.23 | 277.69 | -53.35 | 0/0/0 | 0/0/0 | 2980.6 | 2981.1 | no | no |  |
| contraction | matmul m=400 k=12 n=4 dtype=c64 shapes=1 threads=2 baseline=team-kept | report | 9567.45 | 9374.31 | -2.02 | 8796.68 | 8786.12 | 833.97 | 671.18 | -19.52 | 0/0/0 | 0/0/0 | 2984.4 | 2984.1 | no | no |  |
| contraction | matmul m=400 k=12 n=4 dtype=c64 shapes=1 threads=2 baseline=token-per-call | report | 9599.75 | 9378.91 | -2.30 | 15764.65 | 15892.20 | -6097.51 | -6440.50 | -5.63 | 0/0/0 | 0/0/0 | 2984.9 | 2984.8 | no | no |  |
| contraction | matmul m=400 k=12 n=4 dtype=c64 shapes=1 threads=4 baseline=team-kept | report | 13223.67 | 12984.90 | -1.81 | 12365.40 | 12427.72 | 1011.17 | 685.53 | -32.20 | 0/0/0 | 0/0/0 | 2984.1 | 2983.9 | no | no |  |
| contraction | matmul m=400 k=12 n=4 dtype=c64 shapes=1 threads=4 baseline=token-per-call | report | 13344.38 | 13105.29 | -1.79 | 35566.54 | 35586.79 | -22092.36 | -22320.25 | -1.03 | 0/0/0 | 0/0/0 | 2985.1 | 2985.2 | no | no |  |
| contraction | matmul m=400 k=12 n=4 dtype=c64 shapes=64 threads=1 baseline=seq | report | 3395.83 | 2958.93 | -12.87 | 2715.65 | 2678.77 | 687.05 | 282.65 | -58.86 | 0/0/0 | 0/0/0 | 2973.3 | 2972.2 | no | no |  |
| contraction | matmul m=400 k=12 n=4 dtype=c64 shapes=64 threads=2 baseline=team-kept | report | 10235.89 | 9834.65 | -3.92 | 9189.79 | 9187.56 | 1113.80 | 704.21 | -36.77 | 0/0/0 | 0/0/0 | 2981.3 | 2981.2 | no | no |  |
| contraction | matmul m=400 k=12 n=4 dtype=c64 shapes=64 threads=2 baseline=token-per-call | report | 10263.85 | 9827.23 | -4.25 | 16236.51 | 16189.45 | -5934.85 | -6299.92 | -6.15 | 0/0/0 | 0/0/0 | 2982.9 | 2982.7 | no | no |  |
| contraction | matmul m=400 k=12 n=4 dtype=c64 shapes=64 threads=4 baseline=team-kept | report | 13888.63 | 13411.45 | -3.44 | 12832.92 | 12793.24 | 1150.62 | 728.88 | -36.65 | 0/0/0 | 0/0/0 | 2982.6 | 2982.4 | no | no |  |
| contraction | matmul m=400 k=12 n=4 dtype=c64 shapes=64 threads=4 baseline=token-per-call | report | 13972.22 | 13530.35 | -3.16 | 35986.49 | 35983.68 | -21884.12 | -22325.00 | -2.01 | 0/0/0 | 0/0/0 | 2984.0 | 2984.4 | no | no |  |
| contraction | matmul m=400 k=12 n=4 dtype=c64 shapes=8 threads=1 baseline=seq | report | 3118.76 | 2659.96 | -14.71 | 2341.85 | 2325.50 | 770.70 | 338.43 | -56.09 | 0/0/0 | 0/0/0 | 2974.7 | 2973.7 | no | no |  |
| contraction | matmul m=400 k=12 n=4 dtype=c64 shapes=8 threads=2 baseline=team-kept | report | 10089.22 | 9731.31 | -3.55 | 9000.92 | 9008.01 | 1171.78 | 762.48 | -34.93 | 0/0/0 | 0/0/0 | 2983.0 | 2982.2 | no | no |  |
| contraction | matmul m=400 k=12 n=4 dtype=c64 shapes=8 threads=2 baseline=token-per-call | report | 10084.19 | 9697.10 | -3.84 | 16022.31 | 15994.44 | -5826.25 | -6217.00 | -6.71 | 0/0/0 | 0/0/0 | 2983.9 | 2983.6 | no | no |  |
| contraction | matmul m=400 k=12 n=4 dtype=c64 shapes=8 threads=4 baseline=team-kept | report | 13727.48 | 13283.76 | -3.23 | 12595.96 | 12610.12 | 1307.15 | 842.33 | -35.56 | 0/0/0 | 0/0/0 | 2983.2 | 2982.8 | no | no |  |
| contraction | matmul m=400 k=12 n=4 dtype=c64 shapes=8 threads=4 baseline=token-per-call | report | 13856.76 | 13382.50 | -3.42 | 35858.00 | 35756.60 | -21855.57 | -22191.39 | -1.54 | 0/0/0 | 0/0/0 | 2984.5 | 2984.5 | no | no |  |
| contraction | matmul m=400 k=12 n=4 dtype=f64 shapes=1 threads=1 baseline=seq | report | 1393.76 | 1064.62 | -23.62 | 735.67 | 725.03 | 658.67 | 338.54 | -48.60 | 0/0/0 | 0/0/0 | 2979.2 | 2977.3 | no | no |  |
| contraction | matmul m=400 k=12 n=4 dtype=f64 shapes=1 threads=2 baseline=team-kept | report | 1453.25 | 1152.47 | -20.70 | 857.88 | 810.72 | 592.13 | 347.94 | -41.24 | 0/0/0 | 0/0/0 | 2980.0 | 2978.8 | no | no |  |
| contraction | matmul m=400 k=12 n=4 dtype=f64 shapes=1 threads=2 baseline=token-per-call | report | 1439.70 | 1137.87 | -20.96 | 8018.35 | 7947.30 | -6581.05 | -6810.14 | -3.48 | 0/0/0 | 0/0/0 | 2984.8 | 2984.1 | no | no |  |
| contraction | matmul m=400 k=12 n=4 dtype=f64 shapes=1 threads=4 baseline=team-kept | report | 1498.20 | 1175.92 | -21.51 | 793.82 | 738.68 | 711.42 | 436.63 | -38.63 | 0/0/0 | 0/0/0 | 2980.8 | 2979.2 | no | no |  |
| contraction | matmul m=400 k=12 n=4 dtype=f64 shapes=1 threads=4 baseline=token-per-call | report | 1490.11 | 1168.42 | -21.59 | 23502.32 | 23453.37 | -21998.67 | -22286.19 | -1.31 | 0/0/0 | 0/0/0 | 2985.6 | 2985.4 | no | no |  |
| contraction | matmul m=400 k=12 n=4 dtype=f64 shapes=64 threads=1 baseline=seq | report | 1964.74 | 1469.77 | -25.19 | 1093.80 | 1108.53 | 873.10 | 353.94 | -59.46 | 0/0/0 | 0/0/0 | 2971.4 | 2970.1 | no | no |  |
| contraction | matmul m=400 k=12 n=4 dtype=f64 shapes=64 threads=2 baseline=team-kept | report | 2014.90 | 1530.26 | -24.05 | 1231.64 | 1182.27 | 799.58 | 350.88 | -56.12 | 0/0/0 | 0/0/0 | 2973.2 | 2971.4 | no | no |  |
| contraction | matmul m=400 k=12 n=4 dtype=f64 shapes=64 threads=2 baseline=token-per-call | report | 2013.78 | 1526.99 | -24.17 | 8274.78 | 8234.82 | -6254.49 | -6707.02 | -7.24 | 0/0/0 | 0/0/0 | 2983.4 | 2983.3 | no | no |  |
| contraction | matmul m=400 k=12 n=4 dtype=f64 shapes=64 threads=4 baseline=team-kept | report | 2064.66 | 1543.12 | -25.26 | 1199.07 | 1168.71 | 872.36 | 378.26 | -56.64 | 0/0/0 | 0/0/0 | 2973.3 | 2972.2 | no | no |  |
| contraction | matmul m=400 k=12 n=4 dtype=f64 shapes=64 threads=4 baseline=token-per-call | report | 2050.88 | 1540.93 | -24.86 | 23802.49 | 23763.58 | -21735.91 | -22206.65 | -2.17 | 0/0/0 | 0/0/0 | 2985.4 | 2985.2 | no | no |  |
| contraction | matmul m=400 k=12 n=4 dtype=f64 shapes=8 threads=1 baseline=seq | report | 1698.53 | 1195.22 | -29.63 | 755.24 | 743.11 | 940.85 | 449.15 | -52.26 | 0/0/0 | 0/0/0 | 2975.0 | 2971.2 | no | no |  |
| contraction | matmul m=400 k=12 n=4 dtype=f64 shapes=8 threads=2 baseline=team-kept | report | 1762.24 | 1256.37 | -28.71 | 913.36 | 867.06 | 855.54 | 404.93 | -52.67 | 0/0/0 | 0/0/0 | 2977.7 | 2975.2 | no | no |  |
| contraction | matmul m=400 k=12 n=4 dtype=f64 shapes=8 threads=2 baseline=token-per-call | report | 1759.68 | 1255.85 | -28.63 | 8035.89 | 7984.53 | -6274.19 | -6743.90 | -7.49 | 0/0/0 | 0/0/0 | 2984.4 | 2983.8 | no | no |  |
| contraction | matmul m=400 k=12 n=4 dtype=f64 shapes=8 threads=4 baseline=team-kept | report | 1802.14 | 1289.28 | -28.46 | 905.18 | 856.80 | 917.74 | 435.36 | -52.56 | 0/0/0 | 0/0/0 | 2977.8 | 2976.4 | no | no |  |
| contraction | matmul m=400 k=12 n=4 dtype=f64 shapes=8 threads=4 baseline=token-per-call | report | 1789.08 | 1282.78 | -28.30 | 23546.66 | 23518.64 | -21727.18 | -22234.51 | -2.34 | 0/0/0 | 0/0/0 | 2985.1 | 2985.3 | no | no |  |
| ops | neg n=1024 | report | 710.48 | 236.89 | -66.66 | 156.25 | 149.64 | 554.52 | 87.15 | -84.28 | 0/0/0 | 0/0/0 | 2982.8 | 2982.6 | no | no |  |
| ops | neg n=4 | gate | 249.02 | 72.31 | -70.96 | 64.24 | 64.12 | 184.88 | 8.64 | -95.33 | 0/6/0 | 6/0/0 | 2981.9 | 2981.1 | no | no |  |
| ops | neg n=64 | report | 273.88 | 80.58 | -70.58 | 73.68 | 73.00 | 200.06 | 7.85 | -96.08 | 0/0/0 | 0/0/0 | 2981.9 | 2982.2 | no | no |  |
| contraction | matmul 16x16 bare=one_item | report |  | 510.03 |  |  | 207.81 |  | 301.81 |  |  | 0/0/0 |  | 2980.8 |  |  | AFTER-only |
| contraction | matmul 16x16 bare=plan | report |  | 513.18 |  |  | 335.01 |  | 177.34 |  |  | 0/0/0 |  | 2980.2 |  |  | AFTER-only |
| contraction | matmul 2x2 bare=one_item | report |  | 223.60 |  |  | 17.84 |  | 206.68 |  |  | 0/0/0 |  | 2979.4 |  |  | AFTER-only |
| contraction | matmul 4x4 bare=one_item | report |  | 254.09 |  |  | 22.90 |  | 231.16 |  |  | 0/0/0 |  | 2979.8 |  |  | AFTER-only |
| contraction | matmul 4x4 bare=plan | report |  | 249.66 |  |  | 134.99 |  | 114.55 |  |  | 0/0/0 |  | 2980.8 |  |  | AFTER-only |
| contraction | matmul 8x8 bare=one_item | report |  | 414.94 |  |  | 133.73 |  | 285.08 |  |  | 0/0/0 |  | 2980.4 |  |  | AFTER-only |
| contraction | matmul 8x8 bare=plan | report |  | 417.02 |  |  | 251.22 |  | 165.01 |  |  | 0/0/0 |  | 2980.9 |  |  | AFTER-only |
| contraction | matmul alt_2x2_3x2 bare=one_item | report |  | 379.91 |  |  | 64.85 |  | 314.03 |  |  | 0/0/0 |  | 2980.8 |  |  | AFTER-only |
| contraction | matmul alt_2x2_3x2 bare=plan | report |  | 376.83 |  |  | 188.42 |  | 183.88 |  |  | 0/0/0 |  | 2980.5 |  |  | AFTER-only |
| ops | add_vs_loop n=1024 | report |  | 353.19 |  |  | 256.64 |  | 95.90 |  |  | 0/0/0 |  | 2983.8 |  |  | AFTER-only |
| ops | add_vs_loop n=16384 | report |  | 2757.05 |  |  | 3494.77 |  | -752.60 |  |  | 0/0/0 |  | 2980.6 |  |  | AFTER-only |
| ops | add_vs_loop n=262144 | report |  | 81045.45 |  |  | 87972.75 |  | -3720.85 |  |  | 0/0/1 |  | 2974.2 |  |  | AFTER-only |
| ops | neg_vs_loop n=1024 | report |  | 233.84 |  |  | 248.04 |  | -9.50 |  |  | 0/0/0 |  | 2982.4 |  |  | AFTER-only |
| ops | neg_vs_loop n=16384 | report |  | 2148.70 |  |  | 3239.40 |  | -1089.47 |  |  | 0/0/0 |  | 2979.1 |  |  | AFTER-only |
| ops | neg_vs_loop n=262144 | report |  | 56122.75 |  |  | 56205.75 |  | -94.50 |  |  | 0/0/0 |  | 2973.8 |  |  | AFTER-only |
